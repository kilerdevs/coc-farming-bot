"""CLI entrypoint for the Clash of Clans farming bot.

For a graphical control panel with live stats and logs, run gui.py instead.
"""

import threading

import bot_core
import bot_logging
import config as config_module
import stats as stats_module


def main():
    config = config_module.load_config()
    stats = stats_module.load_stats(bot_core.BASE_DIR / config["paths"]["stats_file"])
    logger = bot_logging.setup_logging(log_file=bot_core.BASE_DIR / config["paths"]["log_file"])

    stop_event = threading.Event()
    runner = bot_core.BotRunner(config=config, stats=stats, logger=logger, stop_event=stop_event)

    try:
        runner.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user, stopping...")
        stop_event.set()


if __name__ == "__main__":
    main()
