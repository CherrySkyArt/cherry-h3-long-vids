from typing_extensions import override

from comfy_api.latest import ComfyExtension

from .nodes import CherryExtendLatent, CherryLoadH3Latent, CherrySaveH3Latent, CherryTrimExtend


class CherryH3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type]:
        return [CherrySaveH3Latent, CherryLoadH3Latent, CherryExtendLatent, CherryTrimExtend]


async def comfy_entrypoint() -> CherryH3Extension:
    return CherryH3Extension()
