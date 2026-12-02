"""Separate image/block allocation bounds from individual HTTP range bounds."""
MAX_IMAGE_BYTES = 1024 * 2**20
MAX_BLOCK_BYTES = MAX_IMAGE_BYTES
MAX_REQUEST_BYTES = 64 * 2**20
