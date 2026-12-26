from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import sqlite3
import os
import re
import calendar
import shutil
from datetime import datetime
import cv2
import base64
import numpy as np
import json
import hmac
import hashlib
import secrets
import smtplib
from email.message import EmailMessage
from datetime import timedelta, timezone
import threading
import webbrowser
from db import connect

# Local development only: reads a .env file if python-dotenv is installed.
# On Render the real Environment variables are used, so this is optional.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key")

# Key the kiosk page sends so it can scan faces without an admin login.
# Set a real value:  set KIOSK_KEY=your-secret   (Windows)  /  export KIOSK_KEY=your-secret
KIOSK_KEY = os.environ.get("KIOSK_KEY", "change-this-key")

# Re-read template files when they change (needed because debug=False).
app.config["TEMPLATES_AUTO_RELOAD"] = True