extends Node3D

@export var rotation_speed: float = 0.005
@export var zoom_speed: float = 0.25
@export var min_distance: float = 1.2
@export var max_distance: float = 10.0

@onready var camera: Camera3D = $Camera3D

var _yaw: float = 0.0
var _pitch: float = -0.3

func _ready() -> void:
	_update_rotation()

func _unhandled_input(event: InputEvent) -> void:
	# Rotate the camera while holding down the RIGHT mouse button
	if event is InputEventMouseMotion and Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT):
		_yaw -= event.relative.x * rotation_speed
		_pitch = clamp(_pitch - event.relative.y * rotation_speed, -PI * 0.48, PI * 0.48)
		_update_rotation()
	
	# Zoom in/out with the mouse wheel
	elif event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP and event.pressed:
			camera.position.z = clamp(camera.position.z - zoom_speed, min_distance, max_distance)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN and event.pressed:
			camera.position.z = clamp(camera.position.z + zoom_speed, min_distance, max_distance)

func _update_rotation() -> void:
	rotation = Vector3(_pitch, _yaw, 0.0)
