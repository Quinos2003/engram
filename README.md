# engram

A store that keeps text as the source of truth and holds model-native views of it:
token counts, and compressed KV-cache segments per model. Reads hand a local model
ready-made KV segments, so it does not re-read the text. Updates, deletes and
as-of reads work on those segments.

Status: early. Nothing here is benchmarked yet.
