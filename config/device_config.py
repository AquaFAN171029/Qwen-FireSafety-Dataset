DEVICE_CONFIG = {
    "fire_extinguisher": {
        "class_id": 0,
        "aspect_ratio_file": "inputs/aspect_ratios/fire_extinguisher.txt",
        "equip_dir": "inputs/equip_images/fire_extinguisher",
        "use_equip_reference": True,

        "boxes_per_image_min": 1,
        "boxes_per_image_max": 3,
        "scale_min": 0.18,
        "scale_max": 0.35,

        "prompt": (
             "replace ONLY the red bounding box to the fire extinguisher. "
             "make it appear as if it was always a part of the scene. "
             "consistent illumination with the surroundings."
             "do not change the size of the image."
             "replace the black background with a photorealistic indoor scene."
        ),
        "negative_prompt": (
            "text, watermark, logo, red outline, red rectangle, duplicated objects, "
            "object outside rectangle, distorted"
        ),
    },

    "smoke_detector": {
        "class_id": 1,
        "aspect_ratio_file": "inputs/aspect_ratios/smoke_detector.txt",
        "equip_dir": "inputs/equip_images/smoke_detector",
        "use_equip_reference": True,

        "boxes_per_image_min": 1,
        "boxes_per_image_max": 2,
        "scale_min": 0.08,
        "scale_max": 0.16,

        "prompt": (
            "replace ONLY the red bounding box to the smoke detector. "
             "make it appear as if it was always a part of the scene. "
             "consistent illumination with the surroundings."
             "do not change the size of the image."
             "replace the black background with a photorealistic indoor scene."
        ),
        "negative_prompt": (
            "text, watermark, logo, red outline, red rectangle, wall-mounted detector, distorted"
        ),
    },

    "fire_hydrant": {
        "class_id": 2,
        "aspect_ratio_file": "inputs/aspect_ratios/fire_hydrant.txt",
        "equip_dir": "inputs/equip_images/fire_hydrant",
        "use_equip_reference": True,

        "boxes_per_image_min": 1,
        "boxes_per_image_max": 2,
        "scale_min": 0.18,
        "scale_max": 0.32,

        "prompt": (
            "replace ONLY the red bounding box to the fire hydrant. "
             "make it appear as if it was always a part of the scene. "
             "consistent illumination with the surroundings."
             "do not change the size of the image."
             "replace the black background with a photorealistic outdoor scene."
        ),
        "negative_prompt": (
            "text, watermark, logo, red outline, red rectangle, object outside rectangle, distorted"
        ),
    },

    "fire_alarm_bell": {
        "class_id": 3,
        "aspect_ratio_file": "inputs/aspect_ratios/fire_alarm_bell.txt",
        "equip_dir": "inputs/equip_images/fire_alarm_bell",
        "use_equip_reference": True,

        "boxes_per_image_min": 1,
        "boxes_per_image_max": 3,
        "scale_min": 0.10,
        "scale_max": 0.18,

        "prompt": (
            "replace ONLY the red bounding box to the fire alarm bell. "
             "make it appear as if it was always a part of the scene. "
             "consistent illumination with the surroundings."
             "do not change the size of the image."
             "replace the black background with a photorealistic indoor scene."
        ),
        "negative_prompt": (
            "text, watermark, logo, red outline, red rectangle, object outside rectangle, distorted"
        ),
    },

    "safety_exit_sign": {
        "class_id": 4,
        "aspect_ratio_file": "inputs/aspect_ratios/safety_exit_sign.txt",
        "equip_dir": "inputs/equip_images/safety_exit_sign",  # ←务必保证目录同名
        "use_equip_reference": True,

        "boxes_per_image_min": 1,
        "boxes_per_image_max": 2,
        "scale_min": 0.10,
        "scale_max": 0.22,

        "prompt": (
            "replace ONLY the red bounding box to the safety exit sign. "
             "make it appear as if it was always a part of the scene. "
             "consistent illumination with the surroundings."
             "do not change the size of the image."
             "replace the black background with a photorealistic indoor scene."
        ),
        "negative_prompt": (
            "text, watermark, logo, red outline, red rectangle, misspelled text, distorted"
        ),
    },
}