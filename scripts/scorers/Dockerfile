# The official scorers of IFBench and LiveCodeBench. Everything is downloaded
# here, so that they can run without network access.
FROM python:3.11-slim

RUN pip install --no-cache-dir \
    absl-py==2.5.1 emoji==2.16.0 immutabledict==4.3.1 langdetect==1.0.9 \
    nltk==3.10.4 numpy==2.4.6 syllapy==0.8.0 tqdm==4.70.2

ADD https://github.com/allenai/IFBench/archive/36e538d6c7fd293a810c662db36f2e359f87855d.tar.gz /tmp/ifbench.tar.gz
ADD https://github.com/LiveCodeBench/LiveCodeBench/archive/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24.tar.gz /tmp/livecodebench.tar.gz
# NLTK rejects directories that other users can write to, which is how these
# archives are unpacked by default.
RUN mkdir /opt/ifbench /opt/livecodebench \
    && tar -xzf /tmp/ifbench.tar.gz -C /opt/ifbench --strip-components=1 \
        --no-same-permissions \
    && tar -xzf /tmp/livecodebench.tar.gz -C /opt/livecodebench --strip-components=1 \
        --no-same-permissions \
    && rm /tmp/*.tar.gz

ENV PYTHONPATH=/opt/ifbench:/opt/livecodebench \
    NLTK_DATA=/opt/ifbench/ifbench/.nltk_data
# IFBench creates this directory if it is missing, which fails without root. NLTK
# makes some of the files readable only for root.
RUN python -m nltk.downloader -d "$NLTK_DATA" \
        punkt punkt_tab stopwords averaged_perceptron_tagger_eng \
    && chmod -R a+rX "$NLTK_DATA"

COPY score.py /opt/
WORKDIR /tmp
ENTRYPOINT ["python", "/opt/score.py", "/jobs"]
