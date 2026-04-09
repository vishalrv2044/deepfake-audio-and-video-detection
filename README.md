# Deep Fake Audio and Video Detection

A full-stack Python web application for detecting AI-generated and manipulated audio/video media, built with Flask.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

---

## Features

- **Gmail-only Registration** — Users must sign up with a `@gmail.com` address
- **Custom Username** — Each user picks a unique display name
- **Audio Deepfake Detection** — Spectral entropy, prosody analysis, noise floor, breath markers
- **Video Deepfake Detection** — GAN fingerprinting, landmark drift, blink rate, lip-sync offset
- **Full Analysis Reports** — Confidence scores, risk levels, technical metrics, recommendations
- **Analysis History** — All results saved per user account
- **Dashboard & Profile** — Personal stats and account management

---

## Project Structure

```
deepfake-app/
├── app.py                  # Flask app + routes + forensic engine
├── requirements.txt        # Python dependencies
├── instance/
│   └── deepfake.db         # SQLite database (auto-created)
├── templates/
│   ├── base.html           # Base layout with navbar
│   ├── login.html          # Sign in page
│   ├── register.html       # Account creation (Gmail required)
│   ├── dashboard.html      # User dashboard
│   ├── analyze.html        # File upload + analysis
│   ├── history.html        # Analysis history
│   ├── result.html         # Full result detail
│   └── profile.html        # User profile
└── static/
    ├── css/main.css        # All styles
    └── js/main.js          # Client-side utilities
```

---

## Tech Stack

| Layer        | Technology            |
|--------------|-----------------------|
| Backend      | Python 3.x + Flask    |
| Database     | SQLite (via sqlite3)  |
| Auth         | werkzeug password hash|
| Frontend     | HTML5 + CSS3 + Vanilla JS |
| Sessions     | Flask server sessions |

---

## Detection Methodology

### Audio Analysis
- Spectral entropy measurement (natural vs synthetic)
- Prosody rhythm variance detection
- Noise floor characterization
- Fundamental frequency drift analysis
- Breath marker presence/absence

### Video Analysis
- GAN artifact fingerprinting (DCT frequency domain)
- Facial landmark drift across frames
- Blink rate anomaly detection
- Optical flow consistency check
- Lip-sync offset measurement

---

## User Authentication

- Email **must be** a `@gmail.com` address
- Username must be at least 3 characters and unique
- Passwords hashed with `werkzeug` PBKDF2-SHA256
- Session-based authentication
- All analysis results tied to user account

---

## Database Schema

```sql
users (id, username, email, password, avatar, created_at)
analyses (id, user_id, filename, media_type, file_size, verdict, confidence, risk_level, report, created_at)
```

---

*Built for media integrity research and educational demonstration.*
