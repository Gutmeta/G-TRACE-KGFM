FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV GTRACE_REPO_ROOT=/opt/gtrace
ENV PYTHONPATH=/opt/gtrace/KGFM/src

WORKDIR /opt/gtrace

# Build from the repository root:
#   docker build -f KGFM/Dockerfile -t gtrace-kgfm .
# Runtime remains offline; the image uses only Python standard library code.
COPY KGFM /opt/gtrace/KGFM
COPY data/release /opt/gtrace/data/release
COPY schemas /opt/gtrace/schemas

ENTRYPOINT ["python", "-m", "gtrace_kgfm"]
CMD ["--help"]

