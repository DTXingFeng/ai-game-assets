extends SceneTree
func _initialize():
    call_deferred("_verify")
func _verify():
    for f in ["original", "full", "reduced"]:
        var p = load("res://models/" + f + ".glb") as PackedScene
        if p == null:
            quit(1)
            return
        var n = p.instantiate()
        var nodes = n.find_children("*", "MeshInstance3D", true, false)
        var count = 0
        for mesh_node in nodes:
            var mesh = mesh_node.mesh
            for i in range(mesh.get_surface_count()):
                var m = mesh.surface_get_material(i) as StandardMaterial3D
                if m == null or m.albedo_texture == null or m.normal_texture == null or m.metallic_texture == null or m.roughness_texture == null or m.emission_texture == null:
                    push_error(f + " missing texture channel")
                    n.free()
                    quit(2)
                    return
                count += 1
        if count != 3:
            n.free()
            quit(3)
            return
        print("PASS ", f, " surfaces=", count, " albedo/normal/metallic/roughness/emission loaded")
        n.free()
    quit(0)
