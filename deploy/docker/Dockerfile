FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ARG HYPERFLARE_GIT_REV=unknown
LABEL org.opencontainers.image.title="NemoChonk Hyperflare runtime"
LABEL org.opencontainers.image.revision="${HYPERFLARE_GIT_REV}"
LABEL org.opencontainers.image.source="https://github.com/mrdevlorx/nemochonk-fast-inference"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      ibverbs-providers \
      libibverbs1 \
      librdmacm1t64 \
      libnl-3-200 \
      libnl-route-3-200 \
      libnuma1 \
      liburing2 \
 && rm -rf /var/lib/apt/lists/*

RUN usermod -l dev -d /home/dev -m ubuntu && groupmod -n dev ubuntu
RUN install -d -o 1000 -g 1000 /home/dev/.local/share/eurokitty \
                          /home/dev/.cache/flare \
                          /home/dev/.config/flare
COPY flare /opt/nemochonk/bin/flare
RUN chmod 0755 /opt/nemochonk/bin/flare

ENV HOME=/home/dev \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /home/dev/.local/share/eurokitty
ENTRYPOINT ["/opt/nemochonk/bin/flare"]
