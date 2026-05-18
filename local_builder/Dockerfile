FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV GTRACE_REPO_ROOT=/opt/gtrace
ENV PYTHONPATH=/opt/gtrace/local_builder/src

WORKDIR /opt/gtrace

# Build from the repository root:
#   docker build -f local_builder/Dockerfile -t gtrace-local-builder .
# Runtime remains offline; the image uses only Python standard library code.
COPY local_builder /opt/gtrace/local_builder
COPY data/release /opt/gtrace/data/release
COPY schemas /opt/gtrace/schemas

ENTRYPOINT ["python", "-m", "gtrace_local_builder"]
CMD ["--help"]

