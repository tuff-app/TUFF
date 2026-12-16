# TUFF 13.6.0

This release is the work of @betamuh, who wrote the whole change in #84. Thank you!

- The engine can read routed experts stored at 2, 3, 5 or 6 bits, not only 4. This is for mixture-of-experts models in the Gemma and Qwen families.

Nothing changes for the models TUFF offers today. They are all still 4-bit, give the same output and run at the same speed. Measured against 13.5.2 on a 16 GB M2 with Gemma 4 26B, Bonsai 2 2B and Bonsai 2.5 27B.

Importing a model at these widths is not in yet. The importer still only writes 4-bit routed experts, so this update is the reading half.

The Gemma and Qwen engines are updated to 13.6.0 and download automatically the next time you load one of their models. The other engines stay on 13.5.1.
