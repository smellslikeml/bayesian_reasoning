# syntax=docker/dockerfile:1.4

# --- Base Image Selection ---
# The repository's requirements.txt pins `torch~=2.4.0`.
# No official pytorch/pytorch image exists for 2.4.x yet.
# Falling back to the nearest lower version: 2.3.x.
# A -devel image is used to ensure build tools like nvcc are present.
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel

# --- Environment Configuration ---
# Set common environment variables.
# PYTHONUNBUFFERED ensures Python logs are sent straight to the terminal.
# HF_HOME keeps Hugging Face cache within the app directory for better isolation.
ENV CUDA_HOME=/usr/local/cuda-12.1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

# --- System Setup ---
# Create a non-root user and group for security.
RUN groupadd --gid 1001 appuser && \
    useradd --uid 1001 --gid 1001 --create-home --shell /bin/bash appuser

# Install system dependencies.
# git is kept as it can be useful for debugging inside the container.
RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python Dependency Installation (Optimized for Caching) ---
# Copy only the files required for dependency installation first.
# This caches the slow pip install step against source code changes.
COPY requirements.txt setup.py ./

# Authenticate with Hugging Face using a build secret.
# This step is cached as long as requirements.txt/setup.py don't change.
RUN --mount=type=secret,id=hf_token \
    pip install --no-cache-dir huggingface_hub && \
    huggingface-cli login --token "$(cat /run/secrets/hf_token)"

# Install Python dependencies from requirements.txt.
# The `torch` dependency is removed to avoid conflicts with the base image.
RUN sed -i '/torch/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# --- Application Setup ---
# Copy the rest of the application code. This build stage is invalidated
# frequently, but the expensive dependency layers above are preserved.
COPY . .

# Install the project itself in editable mode.
RUN pip install --no-cache-dir -e .

# Create a minimal test dataset required by the experiment script.
COPY <<'JSON' data/test.json
{
  "bayesian_reasoning": [
    {
      "histories": ["A conversation about famous authors."],
      "classes": ["William Shakespeare", "Mark Twain"],
      "evidences": [{"evidence_text": "It was the best of times, it was the worst of times."}],
      "class_elicitation": " The author is",
      "evidence_elicitation": " A quote by the author is: '",
      "class_category": "Authors"
    }
  ]
}
JSON

# Create an entrypoint script to run the experiment.
# This script adapts the example from `src/logprobs.py` to run in a CUDA environment
# and uses a valid, common Llama model.
COPY --chmod=755 <<'PYTHON' /app/run_demo.py
#!/usr/bin/env python
import os
from src.logprobs import collect_logprobs

print("Starting Bayesian Reasoning log-probability collection demo...", flush=True)

# Run the experiment with CUDA-compatible settings, adapted from src/logprobs.py
collect_logprobs(
    dataset="data/test.json",
    models=[
        "openai-community/gpt2-medium",
        # Using a common Llama model that requires authenticated access.
        "meta-llama/Meta-Llama-3-8B-Instruct",
    ],
    model_kwargs=[
        {"trust_remote_code": False},
        # use_auth_token is deprecated and handled by huggingface-cli login.
        {"trust_remote_code": True},
    ],
    model_params=[
        {"device": "cuda", "batch_size": 4},
        # Use a smaller batch size for the larger Llama model to fit in memory.
        {"device": "cuda", "batch_size": 1},
    ],
    model_provider="hf",
    param_mapping_strategy="one_to_one",
    save_results=True,
    save_path="data/test_logprobs.csv",
    # Set verbose to True to see progress during model download and processing.
    verbose=True,
)

print("\nDemo finished. Log probabilities saved to data/test_logprobs.csv", flush=True)
PYTHON

# --- Final Touches ---
# Change ownership of the app directory to the non-root user.
RUN chown -R appuser:appuser /app

# Switch to the non-root user.
USER appuser

# Set the command to run the demo script.
CMD ["/app/run_demo.py"]
