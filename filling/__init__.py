from filling import diffueraser, diffusion, flow, homography, propainter, single_frame

METHODS = {
    "single_frame": single_frame.fill,
    "flow": flow.fill,
    "homography": homography.fill,
    "diffusion": diffusion.fill,
    "propainter": propainter.fill,
    "diffueraser": diffueraser.fill,
}


def fill(frames, masks, method, **settings):
    return METHODS[method](frames, masks, **settings)
