# ABC Credit — live generated questions

Groq now chooses the next missing field and generates its question from the applicant's
validated answers. The trained local CatBoost model alone makes the credit decision.

## Run on Windows
Open PowerShell:

```powershell
cd C:\Users\Nassir\Downloads\abc
python -m pip install -r requirements.txt
python run_chatbot.py --port 8002
```