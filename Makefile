# Frame extraction + pipeline runner for the handball POC.
#
# Override variables on the command line, e.g.
#   make frames INTERVAL=30
#   make sample SAMPLE_COUNT=20
#   make frame-at AT=00:15:42

VIDEO       ?= input/test_video.mp4
FRAMES_DIR  ?= input/frames
OUTPUT_DIR  ?= output

# Interval-based extraction (seconds between frames)
INTERVAL    ?= 60

# Evenly-spaced sample over the whole video
SAMPLE_COUNT ?= 10

# Single-frame extraction timestamp (HH:MM:SS or seconds)
AT          ?= 00:00:30

# JPEG quality for extracted frames (2 = visually lossless, larger files)
JPEG_Q      ?= 2

FFMPEG      ?= ffmpeg
FFPROBE     ?= ffprobe

.PHONY: help info sample frames frame-at keyframes run clean clean-frames clean-output

help:
	@echo "Targets:"
	@echo "  make info           - show video duration / fps / resolution"
	@echo "  make sample         - extract SAMPLE_COUNT evenly spaced frames (default 10)"
	@echo "  make frames         - extract one frame every INTERVAL seconds (default 60)"
	@echo "  make frame-at AT=.. - extract a single frame at AT (HH:MM:SS or seconds)"
	@echo "  make keyframes      - extract only I-frames (fast, scene-cut aligned)"
	@echo "  make run            - run the pipeline on everything in input/"
	@echo "  make clean-frames   - remove $(FRAMES_DIR)"
	@echo "  make clean-output   - remove $(OUTPUT_DIR)"
	@echo "  make clean          - both of the above"
	@echo ""
	@echo "Variables: VIDEO=$(VIDEO) FRAMES_DIR=$(FRAMES_DIR) INTERVAL=$(INTERVAL)s SAMPLE_COUNT=$(SAMPLE_COUNT) AT=$(AT)"

info:
	@$(FFPROBE) -v error -show_entries format=duration:stream=width,height,r_frame_rate,codec_name \
		-of default=noprint_wrappers=1 $(VIDEO)

sample:
	@mkdir -p $(FRAMES_DIR)
	@DURATION=$$($(FFPROBE) -v error -show_entries format=duration -of csv=p=0 $(VIDEO) | cut -d. -f1); \
	if [ -z "$$DURATION" ] || [ "$$DURATION" -lt 1 ]; then echo "Could not read video duration"; exit 1; fi; \
	STEP=$$(( DURATION / $(SAMPLE_COUNT) )); \
	if [ "$$STEP" -lt 1 ]; then STEP=1; fi; \
	echo "Video is $${DURATION}s; sampling every $${STEP}s (~$(SAMPLE_COUNT) frames)"; \
	i=0; t=0; \
	while [ $$i -lt $(SAMPLE_COUNT) ] && [ $$t -lt $$DURATION ]; do \
		idx=$$(printf '%04d' $$i); \
		$(FFMPEG) -y -hide_banner -loglevel error -ss $$t -i $(VIDEO) \
			-frames:v 1 -q:v $(JPEG_Q) \
			"$(FRAMES_DIR)/sample_$${idx}_t$${t}s.jpg"; \
		i=$$(( i + 1 )); t=$$(( t + STEP )); \
	done; \
	echo "Wrote $$i frames to $(FRAMES_DIR)/"

frames:
	@mkdir -p $(FRAMES_DIR)
	@DURATION=$$($(FFPROBE) -v error -show_entries format=duration -of csv=p=0 $(VIDEO) | cut -d. -f1); \
	if [ -z "$$DURATION" ] || [ "$$DURATION" -lt 1 ]; then echo "Could not read video duration"; exit 1; fi; \
	echo "Video is $${DURATION}s; extracting one frame every $(INTERVAL)s"; \
	i=0; t=0; \
	while [ $$t -lt $$DURATION ]; do \
		idx=$$(printf '%04d' $$i); \
		$(FFMPEG) -y -hide_banner -loglevel error -ss $$t -i $(VIDEO) \
			-frames:v 1 -q:v $(JPEG_Q) \
			"$(FRAMES_DIR)/frame_$${idx}_t$${t}s.jpg"; \
		i=$$(( i + 1 )); t=$$(( t + $(INTERVAL) )); \
	done; \
	echo "Wrote $$i frames to $(FRAMES_DIR)/"

frame-at:
	@mkdir -p $(FRAMES_DIR)
	@SAFE_AT=$$(echo "$(AT)" | tr ':' '_'); \
	$(FFMPEG) -y -hide_banner -loglevel warning -ss $(AT) -i $(VIDEO) \
		-frames:v 1 -q:v $(JPEG_Q) \
		"$(FRAMES_DIR)/at_$${SAFE_AT}.jpg" && \
	echo "Wrote $(FRAMES_DIR)/at_$${SAFE_AT}.jpg"

keyframes:
	@mkdir -p $(FRAMES_DIR)
	$(FFMPEG) -y -hide_banner -loglevel warning -skip_frame nokey -i $(VIDEO) \
		-vsync vfr -q:v $(JPEG_Q) \
		"$(FRAMES_DIR)/key_%04d.jpg"
	@ls $(FRAMES_DIR)/key_*.jpg | wc -l | xargs -I{} echo "Wrote {} keyframes to $(FRAMES_DIR)/"

run:
	uv run python main.py

clean-frames:
	rm -rf $(FRAMES_DIR)

clean-output:
	rm -rf $(OUTPUT_DIR)/*

clean: clean-frames clean-output
