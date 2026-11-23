# Linux environment for this repository, with a C++17 compiler. Default command: build the C++ code and run the tests.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x reproduce.sh
CMD ["./reproduce.sh", "test"]
