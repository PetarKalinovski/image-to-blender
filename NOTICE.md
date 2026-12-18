# Project and model notices

Image to Blender is an independent project by [Petar Kalinovski](https://github.com/PetarKalinovski). Tencent is not affiliated with, associated with, sponsoring or endorsing this project. The software runs on your computer or in your own Modal workspace.

## Shape generation

The optional image-to-mesh stage uses **Tencent Hunyuan3D 2.1**. Before using that stage, review the [community license and acceptable use policy](docs/model-license.txt), including the territorial restrictions and sections 5(a) and 5(b). Check the [current upstream agreement](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) for changes. The Blender-only sample runs independently of the model.

The loader downloads a [pinned upstream revision](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/82920d643c0dc2f7bfd7255f45f62d386edfe60c) and the [shape configuration and weights](https://huggingface.co/tencent/Hunyuan3D-2.1/tree/0b94677654c57bb9a6b6845cd7b704ccf551d327/hunyuan3d-dit-v2-1) separately. The repository contains neither checkpoint files nor the upstream source tree. See [the model notice](Notice.txt) and [upstream dependency notices](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/Notice.txt).

## Code and media

The sample PNG was rendered from an original procedural vase. The turntable shows the model's reconstruction after the two example Blender jobs. The portrait loops show original characters with additional rigging, motion, shading and rendering. Source portraits, character assets and recordings are not included.

All rights in the original code and media are reserved by their respective owners. No additional license to redistribute the characters or media is granted here. Blender, Modal, MediaPipe, libigl, xatlas and other dependencies have their own terms. Use only assets you have permission to process.
