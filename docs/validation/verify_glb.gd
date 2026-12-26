extends SceneTree
func _initialize():
    call_deferred("_verify")
func _verify():
    for f in ["lantern", "lantern_clean", "optimized", "collider"]:
        var p = load("res://models/" + f + ".glb") as PackedScene
        if p == null:
            push_error("Import failed: " + f)
            quit(1)
            return
        var n = p.instantiate()
        var meshes = n.find_children("*", "MeshInstance3D", true, false).size()
        var shapes = n.find_children("*", "CollisionShape3D", true, false).size()
        if n is MeshInstance3D:
            meshes += 1
        if meshes + shapes == 0:
            push_error("No geometry: " + f)
            n.free()
            quit(1)
            return
        print("PASS ", f, " mesh_nodes=", meshes, " collision_shapes=", shapes)
        n.free()
    quit(0)
