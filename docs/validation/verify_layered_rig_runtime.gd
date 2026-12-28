extends SceneTree
# Read the independently produced FK oracle after importing the generated scene.
func _initialize() -> void:
	call_deferred("verify")

func fail(message: String) -> void:
	push_error(message)
	quit(1)

func vec(data: Array) -> Vector2:
	return Vector2(float(data[0]), float(data[1]))

func verify() -> void:
	var file := FileAccess.open("res://oracle.json", FileAccess.READ)
	if file == null:
		fail("Missing oracle")
		return
	var oracle: Dictionary = JSON.parse_string(file.get_as_text())
	var scene := load("res://character_rig/character_rig.tscn") as PackedScene
	if scene == null:
		fail("Rig import failed")
		return
	var rig := scene.instantiate() as Node2D
	root.add_child(rig)
	rig.position = vec(oracle["root_pivot"])
	var bones: Dictionary = {}
	var sprites: Dictionary = {}
	for part in oracle["parts"]:
		var bone := rig.get_node_or_null(NodePath(part["bone_path"])) as Bone2D
		if bone == null:
			fail("Missing Bone2D: " + part["name"])
			return
		var sprite := bone.get_node_or_null(NodePath(part["sprite_name"])) as Sprite2D
		if sprite == null or sprite.texture == null or sprite.texture.get_size() != vec(part["size"]) or sprite.z_index != int(part["draw_order"]):
			fail("Texture or layer contract broken: " + part["name"])
			return
		bones[part["name"]] = bone
		sprites[part["name"]] = sprite
	await process_frame
	var max_error: float = 0.0
	var sample_count: int = 0
	for pose in oracle["poses"]:
		for name in bones:
			bones[name].rotation_degrees = float(pose["angles"].get(name, 0))
		await process_frame
		for part in oracle["parts"]:
			var name: String = part["name"]
			var bone: Bone2D = bones[name]
			var sprite: Sprite2D = sprites[name]
			var expected: Dictionary = pose["expected"][name]
			var corner := sprite.offset - sprite.texture.get_size() / 2.0
			var points := [bone.global_position, sprite.to_global(corner), sprite.to_global(corner + Vector2(sprite.texture.get_width(), 0))]
			for j in range(3):
				var error: float = points[j].distance_to(vec(expected["points"][j]))
				max_error = maxf(max_error, error)
				sample_count += 1
	if max_error > 0.005:
		fail("FK / texture mapping diverged: %s px" % max_error)
		return
	print("PASS: %s textures and Z indices, %s poses, %s point checks, max error %.8f px" % [bones.size(), oracle["poses"].size(), sample_count, max_error])
	quit()
