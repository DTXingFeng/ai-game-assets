extends SceneTree
# Run after importing registered.png and registered.tres under the Godot project root.

func _initialize() -> void:
	call_deferred("verify")

func verify() -> void:
	var frames := load("res://registered.tres") as SpriteFrames
	if frames == null or frames.get_frame_count("default") != 4:
		push_error("Expected four imported SpriteFrames.")
		quit(1)
		return
	for i in range(4):
		var texture := frames.get_frame_texture("default", i) as AtlasTexture
		if texture == null or texture.region != Rect2(i * 240, 0, 240, 240) or texture.get_size() != Vector2(240, 240):
			push_error("Unexpected texture region at frame %s" % i)
			quit(1)
			return
	var sprite := AnimatedSprite2D.new()
	sprite.sprite_frames = frames
	sprite.centered = true
	sprite.offset = Vector2.ZERO
	sprite.position = Vector2(400, 300)
	root.add_child(sprite)
	sprite.play("default")
	var seen := {}
	for i in range(120):
		await process_frame
		seen[sprite.frame] = true
		if seen.size() == 4:
			break
	if seen.size() != 4 or sprite.position != Vector2(400, 300) or sprite.offset != Vector2.ZERO:
		push_error("Playback did not visit all frames at the same node origin.")
		quit(1)
		return
	print("PASS: 4 imported atlas regions, 4 visited playback frames, shared centered origin")
	quit()
