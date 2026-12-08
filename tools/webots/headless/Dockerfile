FROM ubuntu@sha256:0d5255be560e2d2ddcfbfda88549e9e815ef29e7cd7fc62183d5709e6e2963c6
ENV DEBIAN_FRONTEND=noninteractive
COPY webots_2027a_amd64.deb /tmp/webots.deb
RUN echo 'aeffbd9924152f5c18554027d131ba3b7a424e04892adffe8eac29cb1a3646cf  /tmp/webots.deb' | sha256sum -c - && \
    apt-get update && apt-get install -y --no-install-recommends \
      /tmp/webots.deb xvfb xauth mesa-utils libgl1-mesa-dri python3 python3-pil python3-numpy && \
    rm -f /tmp/webots.deb && rm -rf /var/lib/apt/lists/*
