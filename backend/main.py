# main.py
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from predict import detect_spam, detect_spam_with_cofidence

app = FastAPI()

# Allow frontend origins
app.add_middleware(
    CORSMiddleware,
    # ["*"] Allow all
    allow_origins=["http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "FastAPI server is running"}

@app.post("/check-spam")
async def detect_spam_message(request: Request):
    # read JSON from body
    data = await request.json()
    message = data.get("message", "")
    label = detect_spam(message)
    return {"label": label}

@app.post("/check-spam-with-confidence")
async def detect_spam_message_with_cofidence(request: Request):
    # read JSON from body
    data = await request.json()
    message = data.get("message", "")
    label, confidence = detect_spam_with_cofidence(message)
    return {"label": label, "confidence": confidence}

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
