web: python -u db_init.py --non-fatal && gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --keep-alive 5 --timeout 120 --graceful-timeout 30
