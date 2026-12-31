FROM python:3.12-slim

# Create a dedicated unprivileged user with no home directory or login shell.
RUN groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin sandbox

WORKDIR /submission

USER 10001:10001

ENTRYPOINT ["python3", "-I", "-B"]
