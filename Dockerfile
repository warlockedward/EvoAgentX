
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies if needed (e.g., build-essential for some python libs)
# RUN apt-get update && apt-get install -y build-essential

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install dependencies for Evo-Service (if not in requirements)
RUN pip install fastapi uvicorn networkx pydantic requests

# Copy source code
COPY evo_service.py .
# Copy EvoAgentX source (assuming it's a package or local folder structure)
# For this prototype, we copy the current directory structure
COPY evoagentx/ ./evoagentx/
COPY Wonderful_workflow_corpus/ ./Wonderful_workflow_corpus/

# Expose port
EXPOSE 8000

# Run the service
CMD ["uvicorn", "evo_service:app", "--host", "0.0.0.0", "--port", "8000"]
