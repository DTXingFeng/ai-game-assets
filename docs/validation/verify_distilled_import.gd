extends SceneTree
func _initialize():
	call_deferred("_verify")
func _verify():
	var scene: PackedScene = load("res://assets/relay.glb")
	assert(scene != null, "GLB load failed")
	var instance := scene.instantiate()
	get_root().add_child(instance)
	var nodes := instance.find_children("*", "MeshInstance3D", true, false)
	if instance is MeshInstance3D:
		nodes.append(instance)
	assert(nodes.size() == 4, "Expected four distinct imported mesh nodes")
	var materials := {}
	var surfaces := 0
	var tris := 0
	for mi in nodes:
		for s in mi.mesh.get_surface_count():
			var mat = mi.mesh.surface_get_material(s)
			assert(mat != null, "Missing imported material")
			materials[mat.get_instance_id()] = true
			surfaces += 1
			var a = mi.mesh.surface_get_arrays(s)
			var idx = a[Mesh.ARRAY_INDEX]
			if idx != null and idx.size() > 0:
				tris += idx.size() / 3
			else:
				tris += a[Mesh.ARRAY_VERTEX].size() / 3
	assert(materials.size() == 4 and tris == 652)
	print("PASS GLB: 4 mesh nodes, ", surfaces, " surfaces, ", materials.size(), " materials, ", tris, " triangles")
	var color: Texture2D = load("res://assets/color.png")
	var light: Texture2D = load("res://assets/light.png")
	assert(color != null and light != null and color.get_size() == light.get_size())
	var spec: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://assets/vfx_manifest.json"))
	assert(spec.frame_count_including_terminal == 25)
	var frames := SpriteFrames.new()
	frames.add_animation("burst")
	frames.set_animation_loop("burst", false)
	frames.set_animation_speed("burst", spec.fps)
	for f in spec.frames:
		var coords = f.rect
		var region := Rect2(coords[0], coords[1], coords[2], coords[3])
		assert(Rect2(Vector2.ZERO, color.get_size()).encloses(region))
		var tile := AtlasTexture.new()
		tile.atlas = color
		tile.region = region
		frames.add_frame("burst", tile)
	var sprite := AnimatedSprite2D.new()
	sprite.sprite_frames = frames
	get_root().add_child(sprite)
	sprite.play("burst")
	await create_timer(0.2).timeout
	assert(sprite.frame > 0)
	print("PASS VFX: registered color/light ", color.get_size(), " 25 atlas frames, actual playback frame=", sprite.frame)
	print("Scope: Godot headless resource import and playback, not GPU blend or visual rendering.")
	quit(0)
