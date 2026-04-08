FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install openai gradio pydantic
CMD ["python", "inference.py"]
