FROM pytorch/pytorch:2.9.1-cuda13.0-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 👇 ADD THIS LINE
ENV PYTHONPATH=/app

ENV PYTHONUNBUFFERED=1

CMD ["bash"]
