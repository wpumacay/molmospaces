import mujoco
import numpy as np

# NOTE(wilbert): we only need to patch the segmentation rendering case bc of our usage of the same
# renderer wrapper for the scenemap, which requires the segmentation mask have 3 channels instead of
# only 2 (regular unpatched method) to store the visible body ids


def patched_classic_render(self, *, out: np.ndarray | None = None) -> np.ndarray:
    original_flags = self._scene.flags.copy()
    try:
        # Using segmented rendering for depth makes the calculated depth more
        # accurate at far distances.
        if self._depth_rendering or self._segmentation_rendering:
            self._scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
            self._scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True

        if self._mjr_context is None:
            raise RuntimeError("render cannot be called after close.")

        if self._gl_context:
            self._gl_context.make_current()

        if self._depth_rendering:
            out_shape = (self._height, self._width)
            out_dtype = np.float32
        elif self._segmentation_rendering:
            out_shape = (self._height, self._width, 2)
            out_dtype = np.int32
        else:
            out_shape = (self._height, self._width, 3)
            out_dtype = np.uint8

        if out is not None and out.shape != out_shape:
            raise ValueError(
                f"Expected `out.shape == {out_shape}`. Got `out.shape={out.shape}`"
                " instead. When using depth rendering, the out array should be of"
                " shape `(height, width)`, when using segmentation rendering"
                " `(height, width, 2)`, and otherwise `(height, width, 3)`."
                f" Got `(self.height, self.width)={(self.height, self.width)}`,"
                f" `self._depth_rendering={self._depth_rendering}`, and"
                f" `self._segmentation_rendering={self._segmentation_rendering}`."
            )

        if out is None or out.dtype != out_dtype or not out.flags.c_contiguous:
            buffer = np.empty(out_shape, dtype=out_dtype)
        else:
            buffer = out

        # Render scene and read contents of RGB and depth buffers.
        mujoco.mjr_render(self._rect, self._scene, self._mjr_context)
        if self._depth_rendering:
            mujoco.mjr_readPixels(None, buffer, self._rect, self._mjr_context)

            # Get the distances to the near and far clipping planes.
            extent = self._model.stat.extent
            near = self._model.vis.map.znear * extent
            far = self._model.vis.map.zfar * extent

            # Calculate OpenGL perspective matrix values in float32 precision
            # so they are close to what glFrustum returns
            # https://registry.khronos.org/OpenGL-Refpages/gl2.1/xhtml/glFrustum.xml
            zfar = np.float32(far)
            znear = np.float32(near)

            # We need 64 bits to convert Z from ndc to metric depth without noticeable
            # losses in precision
            out_64 = buffer.astype(np.float64)

            if self._scene.camera[0].orthographic:
                # Orthographic cameras: mapping is linear
                out_64 = zfar - out_64 * (zfar - znear)
            else:
                # Perspective cameras: mapping is hyperbolic
                c_coef = -(zfar + znear) / (zfar - znear)
                d_coef = -(np.float32(2) * zfar * znear) / (zfar - znear)

                # In reverse Z mode the perspective matrix is transformed by
                c_coef = np.float32(-0.5) * c_coef - np.float32(0.5)
                d_coef = np.float32(-0.5) * d_coef

                # Undo OpenGL projection
                # Note: We do not need to take action to convert from window coordinates
                # to normalized device coordinates because in reversed Z mode
                # the mapping is identity
                out_64 = d_coef / (out_64 + c_coef)

            # Cast result back to float32 for backwards compatibility
            # This has a small accuracy cost
            buffer[:] = out_64.astype(np.float32)
        elif self._segmentation_rendering:
            rgb_buffer = np.empty((self._height, self._width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb_buffer, None, self._rect, self._mjr_context)

            # Convert 3-channel uint8 to 1-channel uint32.
            image3 = rgb_buffer.astype(np.uint32)
            segimage = image3[:, :, 0] + image3[:, :, 1] * (2**8) + image3[:, :, 2] * (2**16)

            # Find the maximum segment ID in the image to size the output array correctly
            max_segid = np.max(segimage) if segimage.size > 0 else 0

            # Remap segid to 3-channel (object ID, object type, body ID) triplet.
            # Seg ID 0 is background -- will be remapped to (-1, -1).
            ngeoms = self._scene.ngeom
            segid2output = np.full((max_segid + 1, 2), fill_value=-1, dtype=np.int32)

            def geomid_to_body_id(geomid):
                return self.model.geom_bodyid[geomid]

            visible_geoms = [g for g in self._scene.geoms[:ngeoms] if g.segid != -1]
            visible_segids = np.array([g.segid + 1 for g in visible_geoms], np.int32)
            visible_objid = np.array([g.objid for g in visible_geoms], np.int32)
            visible_objtype = np.array([g.objtype for g in visible_geoms], np.int32)
            visible_bodyid = np.array([geomid_to_body_id(g.objid) for g in visible_geoms], np.int32)

            # Only set values for valid segment IDs that are within bounds
            valid_mask = (visible_segids >= 0) & (visible_segids < segid2output.shape[0])
            if np.any(valid_mask):
                segid2output[visible_segids[valid_mask], 0] = visible_objid[valid_mask]
                segid2output[visible_segids[valid_mask], 1] = visible_objtype[valid_mask]
                segid2output[visible_segids[valid_mask], 2] = visible_bodyid[valid_mask]

            buffer[:] = segid2output[segimage]
        else:
            mujoco.mjr_readPixels(buffer, None, self._rect, self._mjr_context)

        if self._gl_context:
            # If using EGL, OSMesa, or GLFW, the output image is flipped vertically.
            # No flip is needed for Filament.
            buffer[:] = np.flipud(buffer)

        if out is not None:
            if out is not buffer:
                np.copyto(out, buffer, casting="unsafe")
            return out
        return buffer
    finally:
        np.copyto(self._scene.flags, original_flags)
