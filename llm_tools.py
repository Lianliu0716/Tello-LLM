"""
此文件包含Ollama API所需的工具定义（Tool Definitions）。
这些定义以JSON格式描述了可供大语言模型（LLM）使用的函数、
它们的参数以及功能说明。

描述中写明了中文说法与参数的对应关系（例如“向右转”= clockwise、
“半米”= 50 厘米），以减少小模型理解错误。
"""

from config import MAX_MOVE_CM

tools_definitions = [
    {
        'type': 'function',
        'function': {
            'name': 'takeoff',
            'description': '命令无人机从地面起飞。用户说“起飞”、“飞起来”、“升空”时使用。',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'land',
            'description': '命令无人机降落到地面。用户说“降落”、“着陆”、“落地”、“下来”时使用。',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'move',
            'description': (
                '朝指定方向直线移动特定距离（不转向）。'
                f'为了安全，单次最多移动 {MAX_MOVE_CM} 厘米，超过会被拒绝执行。'
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'direction': {
                        'type': 'string',
                        'enum': ['forward', 'back', 'left', 'right', 'up', 'down'],
                        'description': (
                            "移动方向：'forward' = 往前/向前；'back' = 往后/后退；"
                            "'left' = 往左飞；'right' = 往右飞；'up' = 往上/上升；'down' = 往下/下降。"
                        )
                    },
                    'distance_cm': {
                        'type': 'integer',
                        'description': (
                            '移动距离，单位是厘米（公分）。1 米（公尺）= 100 厘米，'
                            '例如“一米”= 100，“半米”= 50，“五十公分”= 50。'
                            f'必须在 20 到 {MAX_MOVE_CM} 之间。'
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
            'description': '原地旋转无人机（转向），不会移动位置。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'direction': {
                        'type': 'string',
                        'enum': ['clockwise', 'counter_clockwise'],
                        'description': (
                            "旋转方向：'clockwise' = 顺时针 = 向右转/右转；"
                            "'counter_clockwise' = 逆时针 = 向左转/左转。"
                        )
                    },
                    'degrees': {
                        'type': 'integer',
                        'description': (
                            '旋转角度（度），必须在 1 到 360 之间。'
                            '“一圈”= 360，“半圈”= 180，“九十度”= 90。'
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
            'description': '获取无人机当前电量百分比。用户问“电量”、“还有多少电”时使用。',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'emergency_stop',
            'description': '紧急情况下立即停止无人机所有电机（无人机会直接掉下来）。只有用户明确说“紧急停止”、“急停”时才使用，普通的“停”或“降落”请用 land。',
            'parameters': {'type': 'object', 'properties': {}}
        }
    }
]
