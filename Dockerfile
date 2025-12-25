# ==============================
# LESSON 10: DOCKERFILE
# ==============================

# 1️⃣ Base image (Python environment)
FROM python:3.10-slim

# 2️⃣ Set working directory inside container
WORKDIR /app

# 3️⃣ Copy all project files into container
COPY . .

# 4️⃣ Install required libraries
RUN pip install --no-cache-dir torch fastapi uvicorn

# 5️⃣ Expose API port
EXPOSE 8000

# 6️⃣ Start FastAPI server
CMD ["uvicorn", "lesson9_api:app", "--host", "0.0.0.0", "--port", "8000"]
