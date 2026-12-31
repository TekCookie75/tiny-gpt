FROM python:3.11-bullseye

WORKDIR /workspaces

# update base image layer
RUN apt update 
RUN apt install -y curl sudo python3-venv

# Add developer user and create workspace
RUN useradd -ms /bin/bash -u 1000 -G sudo -g root -d /home/developer developer
RUN mkdir -p /workspaces/py && chown developer /workspaces/py
USER developer

# setup python venv
RUN python3 -m venv py &&  bash -c "source /workspaces/py/bin/activate && pip3 install numpy pandas scikit-learn matplotlib seaborn torch transformers datasets accelerate peft bitsandbytes tqdm jupyterlab faiss-cpu"
