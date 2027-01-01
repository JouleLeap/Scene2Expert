import numpy as np
def book_state(m,d):
 b=m.body('black_book_1_main').id
 g=m.geom('desk_caddy_1_g1').id
 site=m.site('desk_caddy_1_back_contain_region').id
 rel=d.site_xmat[site].reshape(3,3).T@(d.xpos[b]-d.site_xpos[site])
 upright=float(d.xmat[b,8])
 contacts=[int(co.geom[0] if co.geom[1]==g else co.geom[1]) for co in d.contact if g in co.geom]
 bottom=bool(len(contacts) and b in m.geom_bodyid[contacts])
 centered=bool(np.all(np.abs(rel[:2])<m.site_size[site,:2]))
 return dict(bottom=bottom,centered=centered,upright=upright,displacement=rel.tolist(),seated=bool(bottom and centered and upright>.93))
