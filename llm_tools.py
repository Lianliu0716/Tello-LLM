"""
Tool definitions exposed to the LLM (used by both Gemini and Ollama).
Each entry describes a callable drone control function, its parameters,
and explicit phrasing mappings to minimize misinterpretation by smaller models.
"""

from config import MAX_MOVE_CM

tools_definitions = [
    {
        'type': 'function',
        'function': {
            'name': 'takeoff',
            'description': 'Command the drone to take off from the ground. Use when the user asks to take off, launch, or lift off.',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'land',
            'description': 'Command the drone to land safely on the ground. Use when the user asks to land, come down, or touch down.',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'move',
            'description': (
                'Move the drone in a straight line in a specified direction without rotating. '
                f'For safety, each move is capped at {MAX_MOVE_CM} cm; larger distances are rejected.'
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'direction': {
                        'type': 'string',
                        'enum': ['forward', 'back', 'left', 'right', 'up', 'down'],
                        'description': (
                            "Movement direction: 'forward' = move forward/ahead; 'back' = move backward/reverse; "
                            "'left' = strafe left; 'right' = strafe right; 'up' = ascend/rise; 'down' = descend/lower."
                        )
                    },
                    'distance_cm': {
                        'type': 'integer',
                        'description': (
                            'Distance to move in centimeters (cm). 1 meter = 100 cm '
                            '(e.g., "one meter" = 100, "half a meter" = 50). '
                            f'Must be an integer between 20 and {MAX_MOVE_CM}.'
                        )
                    }
                },
                'required': ['direction', 'distance_cm']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'rotate',
            'description': 'Rotate (yaw) the drone in place without changing its position.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'direction': {
                        'type': 'string',
                        'enum': ['clockwise', 'counter_clockwise'],
                        'description': (
                            "Rotation direction: 'clockwise' = turn right / CW; "
                            "'counter_clockwise' = turn left / CCW."
                        )
                    },
                    'degrees': {
                        'type': 'integer',
                        'description': (
                            'Rotation angle in degrees, between 1 and 360. '
                            '"full circle/turn" = 360, "half turn/turn around" = 180, "quarter turn" = 90.'
                        )
                    }
                },
                'required': ['direction', 'degrees']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_battery',
            'description': 'Get the current battery percentage of the drone. Use when the user asks about battery level or remaining power.',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'capture_image',
            'description': (
                'Capture the current camera frame and save it as a PNG image in result/captures/. '
                'Use when the user asks to take a photo, capture an image, take a picture, or save a screenshot.'
            ),
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'emergency_stop',
            'description': (
                'Immediately cut all motors in an emergency (the drone will drop immediately). '
                'Use ONLY when the user explicitly requests an emergency stop / kill motors; '
                'for normal stopping or landing, use land instead.'
            ),
            'parameters': {'type': 'object', 'properties': {}}
        }
    }
]
