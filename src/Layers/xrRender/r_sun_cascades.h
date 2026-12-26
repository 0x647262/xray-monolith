#pragma once
#include "r__dsgraph_types.h"
#include "r__sector.h"
#include "r_sun_ray.h"

namespace sun
{

    struct cascade
    {
        cascade() : size(0.0f), bias(0.0f), reset_chain(false)
        {
        }
        cascade(const cascade& other)
        {
        }

        Fmatrix xform;
        xr_vector<ray> rays;
        u32 resolution;
        float size;
        float bias;
        bool reset_chain;
        bool draw_grass = false;
        float grass_shadow_fade = 0.f;

        CFrustum cull_frustum;
        Fvector3 cull_COP;
        Fmatrix cull_xform;
    };

    struct cascade_frame
    {
        Fmatrix fullxform_inv;
        Fmatrix mdir_View;
        cascade* cascades;
        Fvector eye, view_dir, light_dir;
        Fvector L_dir;
        Fvector L_up;
        Fvector L_pos;
        float light_distance;
    };
} //namespace sun
