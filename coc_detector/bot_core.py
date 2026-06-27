"""Core bot loop, refactored from the original main.py script.

Exposes BotRunner, a class that can be driven either from the CLI
(main.py) or from the Tkinter GUI (gui.py). All tunable values come
from config.yaml (see config.py).
"""

import os
import random
import sys
import threading
import time
from pathlib import Path

import adbutils
import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

import air_defense_api
import stats as stats_module

BASE_DIR = Path(__file__).resolve().parent

DIGIT_ALLOWLIST = "0123456789"


class TemplateNotFoundError(Exception):
    """Raised when a required UI template never appears on screen."""


class DeviceUnavailableError(Exception):
    """Raised when the ADB device cannot be reached after retries."""


class BotRunner:
    """Runs the farming loop. Call `run()` to start; set `stop_event` to stop."""

    def __init__(self, config, stats, logger, stop_event=None, on_stats_update=None):
        self.config = config
        self.stats = stats
        self.logger = logger
        self.stop_event = stop_event or threading.Event()
        self.on_stats_update = on_stats_update

        self.device = None
        self.reader = None
        self.detector = None
        self.templates = {}
        self.screenshot = None

        self.cycles = 0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self):
        cfg = self.config
        paths = cfg["paths"]

        self.logger.info("Loading air defense detector...")
        model_path = BASE_DIR / paths["model_path"]
        self.detector = air_defense_api.AirDefenseDetector(str(model_path))

        self.logger.info("Loading OCR reader...")
        import easyocr
        try:
            self.reader = easyocr.Reader(['en'], gpu=True)
        except Exception:
            self.logger.warning("GPU OCR unavailable, falling back to CPU.")
            self.reader = easyocr.Reader(['en'], gpu=False)

        self.load_templates()
        self.connect_device()

    def load_templates(self):
        templates_dir = BASE_DIR / self.config["paths"]["templates_dir"]
        names = [
            "attack", "matchmake", "enter_matchmaking", "end_battle", "skip",
            "electro_dragon", "warden", "stone_slammer", "earthquake",
            "baby_dragon", "return_home", "okay_button",
        ]
        for name in names:
            self.templates[name] = PIL.Image.open(templates_dir / f"{name}.png")

    def connect_device(self):
        cfg = self.config["recovery"]
        serial = self.config["device"].get("serial")
        attempts = cfg["adb_max_reconnect_attempts"]
        delay = cfg["adb_reconnect_delay"]

        for attempt in range(1, attempts + 1):
            try:
                if serial:
                    self.device = adbutils.adb.device(serial=serial)
                else:
                    self.device = adbutils.adb.device()
                info = self.device.info
                self.logger.info(f"Connected to device: {info}")
                return
            except Exception as e:
                self.logger.warning(
                    f"ADB connection attempt {attempt}/{attempts} failed: {e}"
                )
                if attempt < attempts:
                    time.sleep(delay)

        raise DeviceUnavailableError("Could not connect to ADB device.")

    # ------------------------------------------------------------------
    # Low-level helpers with error handling / recovery
    # ------------------------------------------------------------------

    def safe_screenshot(self):
        """Take a screenshot, reconnecting the device on failure."""
        cfg = self.config["recovery"]
        attempts = cfg["adb_max_reconnect_attempts"]
        delay = cfg["adb_reconnect_delay"]

        for attempt in range(1, attempts + 1):
            try:
                return self.device.screenshot()
            except Exception as e:
                self.logger.warning(
                    f"Screenshot failed ({attempt}/{attempts}): {e}. Reconnecting..."
                )
                time.sleep(delay)
                try:
                    self.connect_device()
                except DeviceUnavailableError:
                    pass

        raise DeviceUnavailableError("Could not take a screenshot after reconnect attempts.")

    def safe_shell(self, command):
        """Run an adb shell command, reconnecting the device on failure."""
        cfg = self.config["recovery"]
        attempts = cfg["adb_max_reconnect_attempts"]
        delay = cfg["adb_reconnect_delay"]

        for attempt in range(1, attempts + 1):
            try:
                return self.device.shell(command)
            except Exception as e:
                self.logger.warning(
                    f"ADB command failed ({attempt}/{attempts}): {e}. Reconnecting..."
                )
                time.sleep(delay)
                try:
                    self.connect_device()
                except DeviceUnavailableError:
                    pass

        raise DeviceUnavailableError("Could not run ADB command after reconnect attempts.")

    def tap(self, x, y):
        self.safe_shell(f"input tap {x} {y}")

    def random_delay(self, base, variation, verbose=False):
        delay = base + np.random.uniform(-variation, variation)
        if verbose:
            for remaining in range(int(delay), 0, -1):
                if self.stop_event.is_set():
                    return
                sys.stdout.write(f"\rWaiting for battle to end...: {remaining} s ")
                sys.stdout.flush()
                time.sleep(1)
            fraction = delay - int(delay)
            if fraction > 0:
                time.sleep(fraction)
            print("\rTimes over!       ")
        else:
            time.sleep(delay)

    # ------------------------------------------------------------------
    # Vision helpers
    # ------------------------------------------------------------------

    def detect_loot(self, image, debug=False):
        image = np.array(image)
        crop = image[150:300, 50:300]
        pil_crop = PIL.Image.fromarray(crop)
        if debug:
            pil_crop.show()
        results = self.reader.readtext(crop, detail=0, allowlist=DIGIT_ALLOWLIST)
        if len(results) < 3:
            raise ValueError("Could not detect all loot values.")
        gold = int(results[0].replace(" ", ""))
        elixir = int(results[1].replace(" ", ""))
        dark = int(results[2].replace(" ", ""))
        return gold, elixir, dark

    def ocr_value(self, pil_obraz, box):
        image = np.array(pil_obraz)
        crop = image[box[0]:box[1], box[2]:box[3]]
        results = self.reader.readtext(crop, detail=0, allowlist=DIGIT_ALLOWLIST)
        if len(results) < 1:
            return 0
        return results[0]

    @staticmethod
    def find_template(pil_obraz, pil_szablon):
        obraz = cv2.cvtColor(np.array(pil_obraz), cv2.COLOR_RGB2GRAY)
        szablon = cv2.cvtColor(np.array(pil_szablon), cv2.COLOR_RGB2GRAY)

        if obraz is None or szablon is None:
            return None

        wysokosc, szerokosc = szablon.shape
        wynik = cv2.matchTemplate(obraz, szablon, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(wynik)
        procent_pewnosci = round(max_val * 100, 2)

        return (max_loc[0], max_loc[1], szerokosc, wysokosc, procent_pewnosci)

    def detect_own_gold(self, image, debug=False):
        image = np.array(image)
        crop = image[20:100, 1600:1835]
        pil_crop = PIL.Image.fromarray(crop)
        if debug:
            pil_crop.show()
        results = self.reader.readtext(crop, detail=0, allowlist=DIGIT_ALLOWLIST)
        if len(results) < 1:
            raise ValueError("Could not detect gold value.")
        return int(results[0].replace(" ", "").replace("]", "1"))

    def click_at_template(self, pil_image, template_name, required=False):
        """Find `template_name` in `pil_image` and tap its center.

        If `required` is True and the template can't be found, retries by
        taking fresh screenshots (per config.recovery) and finally raises
        TemplateNotFoundError. If `required` is False, returns False on
        failure without retrying.
        """
        template = self.templates[template_name]
        location = self.find_template(pil_image, template)
        if location:
            x = location[0] + location[2] // 2
            y = location[1] + location[3] // 2
            self.tap(x, y)
            return True

        if not required:
            return False

        cfg = self.config["recovery"]
        attempts = cfg["template_max_attempts"]
        delay = cfg["template_retry_delay"]

        for attempt in range(1, attempts + 1):
            self.logger.warning(
                f"Template '{template_name}' not found, retrying ({attempt}/{attempts})..."
            )
            time.sleep(delay)
            screenshot = self.safe_screenshot()
            location = self.find_template(screenshot, template)
            if location:
                x = location[0] + location[2] // 2
                y = location[1] + location[3] // 2
                self.tap(x, y)
                return True

        raise TemplateNotFoundError(f"Template '{template_name}' not found on screen.")

    def draw_detections(self, image_path, detections):
        """Draw bounding boxes and labels on the image (debugging helper)."""
        img = PIL.Image.open(image_path)
        draw = PIL.ImageDraw.Draw(img)

        try:
            font = PIL.ImageFont.truetype("arial.ttf", 20)
        except Exception:
            font = PIL.ImageFont.load_default()

        for i, detection in enumerate(detections, 1):
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            center_x, center_y = detection['center']

            draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
            label = f"#{i} {confidence:.1%}"
            text_bbox = draw.textbbox((x1, y1 - 25), label, font=font)
            draw.rectangle(text_bbox, fill='red')
            draw.text((x1, y1 - 25), label, fill='white', font=font)
            draw.ellipse([center_x - 5, center_y - 5, center_x + 5, center_y + 5],
                         fill='yellow', outline='red')

        return img

    # ------------------------------------------------------------------
    # Cycle steps
    # ------------------------------------------------------------------

    def print_stats_from_end_screen(self):
        screenshot = self.safe_screenshot()
        precent = str(self.ocr_value(screenshot, (167, 213, 902, 1022)))
        gold_earned = str(self.ocr_value(screenshot, (448, 497, 791, 978))).replace(" ", "")
        elixir_earned = str(self.ocr_value(screenshot, (519, 567, 788, 977))).replace(" ", "")
        dark_earned = str(self.ocr_value(screenshot, (589, 638, 838, 975))).replace(" ", "")
        self.logger.info(f"Destroyed percent: {precent}")
        self.logger.info(
            f"Gold earned: {gold_earned}, Elixir earned: {elixir_earned}, Dark earned: {dark_earned}"
        )

        gold_value = self._to_int(gold_earned, "gold")
        elixir_value = self._to_int(elixir_earned, "elixir")
        dark_value = self._to_int(dark_earned, "dark elixir")
        destroyed_value = self._to_int(precent, "destroyed percent", default=None)

        self.stats = stats_module.record_cycle(
            self.stats, gold_value, elixir_value, dark_value, destroyed_value
        )
        stats_module.save_stats(self.stats, BASE_DIR / self.config["paths"]["stats_file"])

        if self.on_stats_update:
            self.on_stats_update(self.stats)

        self.logger.info(
            "Total earned so far: Gold={}, Elixir={}, Dark={}".format(
                self.stats["earned_gold_total"],
                self.stats["earned_elixir_total"],
                self.stats["earned_dark_elixir_total"],
            )
        )

    def _to_int(self, value, label, default=0):
        try:
            return int(value)
        except (ValueError, TypeError):
            self.logger.warning(f"Could not convert {label} '{value}' to integer, using {default}")
            return default

    def load_into_matchmaking_from_start_menu(self):
        self.click_at_template(self.screenshot, "attack", required=True)
        self.random_delay(0.6, 0.2)
        self.screenshot = self.safe_screenshot()
        self.click_at_template(self.screenshot, "matchmake", required=True)
        self.random_delay(0.6, 0.2)
        self.screenshot = self.safe_screenshot()
        self.click_at_template(self.screenshot, "enter_matchmaking", required=True)
        self.random_delay(5.4, 0.4)

    def check_and_attack(self):
        thresholds = self.config["thresholds"]
        spawns = self.config["spawns"]

        satisfied = False
        while not satisfied and not self.stop_event.is_set():
            self.screenshot = self.safe_screenshot()
            try:
                gold, elixir, dark = self.detect_loot(self.screenshot, debug=False)
                if gold + elixir >= thresholds["min_earning"]:
                    satisfied = True
                    self.logger.info(f"Found sufficient loot: Gold={gold}, Elixir={elixir}, Dark={dark}")
                else:
                    self.logger.info(f"Insufficient loot: Gold={gold}, Elixir={elixir}, Dark={dark}. Retrying...")
                    self.click_at_template(self.screenshot, "skip")
                    time.sleep(2)
            except ValueError as e:
                self.logger.warning(f"Error detecting loot: {e}. Retrying...")
                self.click_at_template(self.screenshot, "skip")
                time.sleep(0.2)

        if self.stop_event.is_set():
            return

        self.screenshot.save(BASE_DIR / "before_attack.png")

        results = self.detector.detect(self.screenshot, conf_threshold=thresholds["air_defense_conf"])
        self.logger.info(f"Found {len(results)} air defenses")
        self.click_at_template(self.screenshot, "earthquake")
        deployed_earthquakes = 0

        for wynik in results:
            srodek_x, srodek_y = wynik["center"]
            for _ in range(3):
                self.tap(srodek_x, srodek_y)
                deployed_earthquakes += 1
                self.random_delay(0.3, 0.1)

        if len(results) < 4:
            remaining = thresholds["earthquake_count"] - deployed_earthquakes
            for _ in range(max(remaining, 0)):
                spawn = random.choice(spawns["fixed_earthquake_spawns"])
                variation = random.randrange(-3, 3)
                self.tap(spawn[0] + variation, spawn[1] + variation)
                self.random_delay(0.3, 0.1)

        self.click_at_template(self.screenshot, "electro_dragon")
        self.random_delay(0.3, 0.1)
        self.logger.info("Deploying dragons...")
        dragon_spawns = list(spawns["dragon_spawns"])
        random.shuffle(dragon_spawns)
        for spawn in dragon_spawns:
            offset_x = np.random.randint(-10, 10)
            offset_y = np.random.randint(-10, 10)
            self.tap(spawn[0] + offset_x, spawn[1] + offset_y)
            self.random_delay(0.3, 0.1)

        self.logger.info("Deploying rest of troops...")
        spawn = random.choice(spawns["rest_spawn_positions"])
        self.click_at_template(self.screenshot, "warden")
        self.random_delay(0.3, 0.1)
        self.tap(spawn[0], spawn[1])
        self.random_delay(0.3, 0.1)
        self.click_at_template(self.screenshot, "stone_slammer")
        self.tap(spawn[0], spawn[1])
        self.random_delay(0.3, 0.1)
        self.click_at_template(self.screenshot, "baby_dragon")
        self.tap(spawn[0], spawn[1])
        self.random_delay(0.3, 0.1)

    def wait_and_handle_exit(self):
        thresholds = self.config["thresholds"]
        self.random_delay(60, 5, verbose=True)

        location = self.find_template(self.safe_screenshot(), self.templates["return_home"])
        destroyed_confidence = location[-1] if location else 0
        self.logger.info(f"Destroyed confidence: {destroyed_confidence}%")

        if destroyed_confidence > thresholds["destroyed_home_confidence"]:
            self.print_stats_from_end_screen()
            self.logger.info("Returning home...")
            self.click_at_template(self.safe_screenshot(), "return_home", required=True)
        else:
            self.logger.info("Ending battle...")
            self.click_at_template(self.safe_screenshot(), "end_battle", required=True)
            self.random_delay(0.6, 0.1)
            self.click_at_template(self.safe_screenshot(), "okay_button", required=True)
            self.random_delay(3, 0.4)
            self.print_stats_from_end_screen()
            self.random_delay(1, 0.2)
            self.click_at_template(self.safe_screenshot(), "return_home", required=True)
            self.logger.info("Confirmed end of battle.")

        self.logger.info("Cycle complete.")

    def check_some_shit(self):
        spawns = self.config["spawns"]
        self.logger.info("Checking some shit...")
        number = random.randrange(0, 3)
        if number == 1:
            self.logger.info("Checking super troops...")
            taps = spawns["check_super_troops"]
        elif number == 2:
            self.logger.info("Checking chat...")
            taps = spawns["check_chat"]
        else:
            self.logger.info("Checking builder tab...")
            taps = spawns["check_builder_tab"]

        for click in taps:
            variation = random.randrange(-5, 5)
            self.tap(click[0] + variation, click[1] + variation)
            self.random_delay(4, 0.5)

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def recover_to_home_screen(self):
        """Best-effort attempt to get back to the main village view after an error."""
        self.logger.info("Attempting to recover to home screen...")
        for _ in range(5):
            if self.stop_event.is_set():
                return
            try:
                screenshot = self.safe_screenshot()
            except DeviceUnavailableError:
                return

            for template_name in ("okay_button", "end_battle", "return_home"):
                if self.click_at_template(screenshot, template_name):
                    self.random_delay(1.5, 0.3)
                    break
            else:
                # Nothing recognizable on screen; fall back to Android "back" key.
                self.safe_shell("input keyevent 4")
                self.random_delay(1.5, 0.3)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        behavior = self.config["behavior"]

        self.setup()
        self.screenshot = self.safe_screenshot()

        while not self.stop_event.is_set():
            self.cycles += 1
            self.logger.info(f"\n--- Starting cycle #{self.cycles} ---")
            try:
                self.screenshot = self.safe_screenshot()
                self.load_into_matchmaking_from_start_menu()

                if random.random() < behavior["skip_attack_chance"]:
                    self.logger.info("Changed my mind, wont attack...")
                    self.click_at_template(self.safe_screenshot(), "end_battle")
                    self.random_delay(4, 0.5)
                    continue

                self.check_and_attack()
                if self.stop_event.is_set():
                    break

                self.wait_and_handle_exit()
                self.random_delay(5, 2)

                if random.random() < behavior["idle_check_chance"]:
                    self.check_some_shit()

            except DeviceUnavailableError as e:
                self.logger.error(f"Device unavailable, stopping bot: {e}")
                break
            except Exception as e:
                self.logger.exception(f"Cycle #{self.cycles} failed: {e}")
                self.recover_to_home_screen()

        self.logger.info("Bot stopped.")
