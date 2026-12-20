MINEASE - AI-BASED DYSLEXIA ASSISTANT

Included:
- app.py: Flask backend supplied by the project owner
- templates/index.html: responsive website interface
- requirements.txt: Python dependencies
- Procfile: web-server start command

IMPORTANT DEPLOYMENT NOTES
1. This project needs a Python hosting service that supports large ML dependencies and enough RAM/disk.
2. The backend downloads/loads EasyOCR, Pegasus Transformers, Whisper, spaCy and LanguageTool models at startup. First startup can take a long time and may exceed free hosting limits. A paid instance with substantial memory and disk is likely required.
3. Create a new Python web service on your hosting provider and upload/push all these files, preserving the templates folder.
4. Build command: pip install -r requirements.txt
5. Start command: gunicorn --workers 1 --threads 2 --timeout 600 app:app
6. Do not commit private keys or personal data. Add upload limits and authentication before public production use.

The public URL is created by the hosting provider after deployment. This package itself does not publish a live URL.
