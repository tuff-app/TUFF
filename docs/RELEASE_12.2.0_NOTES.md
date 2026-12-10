# TUFF 12.2.0

## Faster shared expert

- The shared expert's gate and up projections now run in one GPU dispatch, using kernels built for each model's shapes. Decode on Qwen 4 35B-A3B is about 5 to 6 percent faster.
- Output is unchanged: each value matches the previous two-dispatch path bit for bit.
- Thanks to [@betamuh](https://github.com/betamuh) for the change ([#77](https://github.com/tuff-app/TUFF/pull/77)).

## Compatibility

Engines `gemma-affine` and `qwen-hybrid-affine` are 12.2.0 and download the first time a model from those families loads. The other engines are unchanged. Models, chats and settings are preserved. The app is ad-hoc signed and not notarized.
