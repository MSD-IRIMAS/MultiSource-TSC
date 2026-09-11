FROM tensorflow/tensorflow:2.16.1-gpu

ARG USER_ID=1001
ARG GROUP_ID=1001

# Create the user and group
RUN groupadd -r -g $GROUP_ID myuser && useradd -r -u $USER_ID -g myuser -m -d /home/myuser myuser

ENV SHELL=/bin/bash

ENV PYTHONPATH="/home/myuser/code:/home/myuser/code/src"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    jq \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Set up the working directory and adjust permissions
WORKDIR /home/myuser/code
RUN chown -R myuser:myuser /home/myuser/code

# Copy your repository into the image
COPY --chown=myuser:myuser . /home/myuser/code

# Upgrade pip and install the project + dependencies + dev tools
RUN pip install --upgrade pip

RUN pip install --no-cache-dir .[dev]

USER myuser