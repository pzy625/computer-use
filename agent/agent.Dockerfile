FROM ghcr.io/anthropics/anthropic-quickstarts:computer-use-demo-latest

USER root
RUN pip install redis motor

WORKDIR /home/computeruse/app
COPY agent/agent.py .
COPY computer-use-demo ./computer_use_demo

RUN chown -R computeruse:computeruse /home/computeruse

ENV PYTHONPATH="/home/computeruse/app"

USER computeruse

WORKDIR /home/computeruse
CMD ["sh", "-c", "python3 /home/computeruse/app/agent.py & /home/computeruse/entrypoint.sh"]