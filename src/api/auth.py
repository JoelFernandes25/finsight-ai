import os, jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from datetime import datetime, timedelta, timezone

SECRET_KEY = os.getenv("JWT_SECRET", "finsight-dev-secret")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")

USERS = {
    "alice@nexascale.in": ("Finance", "alice123"),
    "charlie@nexascale.in": ("Engineering", "charlie123"),
    "rohan@nexascale.in": ("Sales", "rohan123"),
    "priya@nexascale.in": ("HR", "priya123"),
    "exec@nexascale.in": ("Executive", "exec123"),
}

def verify_user(email: str, password: str):
    dept, pw = USERS.get(email, (None, None))
    return dept if pw and pw == password else None

def create_token(email: str, department: str):
    exp = datetime.now(timezone.utc) + timedelta(hours=24)
    return jwt.encode({"sub": email, "department": department, "exp": exp}, SECRET_KEY, algorithm="HS256")

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        data = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        return {"user_id": data["sub"], "department": data["department"]}
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")