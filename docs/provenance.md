# Source provenance

- **CAMERA code** comes from the FY2025 Llama runtime first published in CAMERA commit `1c2372eb9579d7af9981be7d021f1682b800200a`. The graph adapter, tokenizer bridge, snapshot loader, QLoRA implementation, trainer and attention-cache implementation retain their original source content. The archive command now accepts a local backbone path. The evaluation command calls the same model, graph and decision-prefix code.
- **Figure** is panel (a) of the overview figure in the paper manuscript. The model architecture is the content of that panel.
- **Weights** are listed under [CAMERA-Llama-3.2](https://huggingface.co/w90q8j/CAMERA-Llama-3.2/tree/ea8d0bcc1a124d6eae3d5a462053705335fe7dd7). It identifies `meta-llama/Llama-3.2-11B-Vision-Instruct` as the base model. See the [license](../licenses/LLAMA-3.2.txt) and [notice](../licenses/LLAMA-3.2-NOTICE.txt).
- **Data acknowledgements** include RavenPack, Wikimedia Commons, Openverse and Audit Analytics. See the [data guide](data.md) for the inputs and availability requirements.
- **Comparison methods** are credited in the manuscript. The FY2025 baseline training bundle is separate from the CAMERA implementation in this repository.
