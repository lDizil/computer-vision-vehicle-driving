FROM --platform=$BUILDPLATFORM ubuntu@sha256:d66b366dac61b575bee2aef07e9c26e8070096fbe84a3d4d3eb0da069b5d76db AS cp313-unpack
COPY cpython.tgz /tmp/cpython.tgz
RUN echo '6b9a3ca15bd1a14613d89ad374d7bd2e020e7a5ac7df2ad0159fd10d8605a182  /tmp/cpython.tgz' | sha256sum -c - && \
    mkdir /python && tar xf /tmp/cpython.tgz -C /python --strip-components=1

FROM mv-webots-headless:r2027a-rig
COPY --from=cp313-unpack /python /opt/mv-python
RUN /opt/mv-python/bin/python3.13 -m venv /opt/mv-model
COPY model-requirements.txt model-wheels.txt /tmp/
COPY wheels /tmp/mv-wheelhouse/
RUN cd /tmp/mv-wheelhouse && awk '{ print $2 "  " $3 }' /tmp/model-wheels.txt | sha256sum -c - && \
    /opt/mv-model/bin/python -m pip download --only-binary=:all: --no-deps --disable-pip-version-check --dest . -r /tmp/model-requirements.txt && \
    sha256sum *.whl | sort > /opt/mv-wheel-sha256.txt && \
    /opt/mv-model/bin/python -m pip install --no-index --no-deps ./*.whl && /opt/mv-model/bin/python -m pip check && \
    /opt/mv-model/bin/python -m pip freeze --all > /opt/mv-pip-freeze.txt && rm -rf /tmp/mv-wheelhouse
