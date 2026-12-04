IMAGE := bond-engine

# Build the image, then run tests + sample demo + benchmark inside it.
run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

test:
	docker build -t $(IMAGE) .
	docker run --rm --entrypoint python $(IMAGE) -m pytest -p no:cacheprovider

.PHONY: run test
