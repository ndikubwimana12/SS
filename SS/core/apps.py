from django.apps import AppConfig

class CoreConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'core'

    def ready(self):
        """Start the detector only for the runserver worker or explicit opt-in."""
        import logging
        import os
        import sys

        logger = logging.getLogger(__name__)

        if getattr(self, '_detector_started', False):
            return

        # Don't start detector for management commands
        management_commands = {
            'check',
            'collectstatic',
            'dbshell',
            'makemigrations',
            'migrate',
            'shell',
            'test',
        }
        if any(command in sys.argv for command in management_commands):
            logger.info('[CORE] Skipping detector start for management command')
            return

        # Check if we should start the detector
        explicit_start = os.environ.get('SS_START_DETECTOR') == '1'
        runserver_worker = 'runserver' in sys.argv and os.environ.get('RUN_MAIN') == 'true'
        
        if not (explicit_start or runserver_worker):
            logger.debug('[CORE] Detector not started (not runserver and no explicit flag)')
            return

        try:
            logger.info('[CORE] Starting detector...')
            
            from core.detector import start_detector
            start_detector()
            self._detector_started = True
            logger.info('[CORE] ✓ Detector started successfully')
        except Exception as e:
            logger.error(f'[CORE] ✗ Failed to start detector: {e}')
            import traceback
            logger.error(traceback.format_exc())
            # Don't raise - let Django continue even if detector fails

