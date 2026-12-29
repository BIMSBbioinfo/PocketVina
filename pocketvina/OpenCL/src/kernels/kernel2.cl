void get_heavy_atom_movable_coords(output_type_cl* tmp, const search_state* m, ligand_atom_coords_cl* coords) {
	int counter = 0;
	for (int i = 0; i < m->model->m_num_movable_atoms; i++) {
		if (m->model->atoms[i].types[0] != EL_TYPE_H) {
			for (int j = 0; j < 3; j++)coords->coords[counter][j] = m->m_coords.coords[i][j];
			counter++;
		}
		else {
			//printf("\n kernel2: removed H atom coords in get_heavy_atom_movable_coords()!");
		}
	}
	//assign 0 for others
	for (int i = counter; i < MAX_NUM_OF_ATOMS; i++) {
		for (int j = 0; j < 3; j++)coords->coords[i][j] = 0;
	}
}


//Generate a random number according to step
float generate_n(PV_READ_ONLY float* pi_map, const int step) {
	return fabs(pi_map[step]) / M_PI;
}

bool metropolis_accept(float old_f, float new_f, float temperature, float n) {
	if (new_f < old_f)return true;
	const float acceptance_probability = exp((old_f - new_f) / temperature);
	bool res = n < acceptance_probability;
	return n < acceptance_probability;
}

static inline int search_map_index(size_t index, int depth, int step) {
	return ((ulong)index * (ulong)depth + (ulong)step) % MAX_NUM_OF_RANDOM_MAP;
}

// Version the entry point with the host launch contract. An older host would
// silently drop searches past its fixed 512 x 32 grid.
__kernel
void kernel2_single(
				const		__global		output_type_cl*			ric,
							__global		const m_cl*				mg,
							PV_READ_ONLY		pre_cl*					pre,
							PV_READ_ONLY		grids_cl*				grids,
							PV_READ_ONLY		random_maps*			random_maps,
							__global		ligand_atom_coords_cl*	coords,
							__global		output_type_cl*			results,
				const		__global		mis_cl*					mis,
				const						int						torsion_size,
				const						int						search_depth,
				const						int						max_bfgs_steps,
				const 						int						rilc_bfgs_enable
) {
	const size_t gll = get_global_id(1) * get_global_size(0) + get_global_id(0);
	if (gll >= (size_t)mis->thread) return; // padding, before any per-search access

	output_type_cl best_out = {0};
	best_out.e = INFINITY; // host rejects a search with no valid minimum
	ligand_atom_coords_cl best_coords = {0};

	{
		float best_e = INFINITY;
		__private visited_cl visited;
		visited_init(&visited);
		search_state m;
		m.model = mg;
		m.m_coords = mg->m_coords;
		m.rigid = mg->ligand.rigid;

		output_type_cl tmp = ric[gll];

		change_cl g = {0};

		output_type_cl candidate;

		for (int step = 0; step < search_depth; step++) {
			candidate = tmp;

			const int map_index = search_map_index(gll, search_depth, step);
			mutate_conf_cl(	map_index,
							&candidate,
							random_maps->int_map,
							random_maps->sphere_map,
							random_maps->pi_map,
							mg->ligand.begin,
							mg->ligand.end,
							mg->atoms,
							&m.m_coords,
							m.rigid.origin[0],
							mis->epsilon_fl,
							mis->mutation_amplitude,
							torsion_size
			);
			if (rilc_bfgs_enable==1){
				rilc_bfgs(	&candidate,
						&g,
						&m,
						pre,
						grids,
						mis,
						torsion_size,
						max_bfgs_steps,
						&visited
				);
			}else{
				bfgs(	&candidate,
						&g,
						&m,
						pre,
						grids,
						mis,
						torsion_size,
						max_bfgs_steps,
						&visited
				);
			}
			
			float n = generate_n(random_maps->pi_map, map_index);

			if (step == 0 || metropolis_accept(tmp.e, candidate.e, 1.2, n)) {

				tmp = candidate;

				set(&tmp, &m.rigid, &m.m_coords,
					mg->atoms, mg->m_num_movable_atoms, mis->epsilon_fl);

				if (tmp.e < best_e) {
					if (rilc_bfgs_enable==1){
						rilc_bfgs(	&tmp,
								&g,
								&m,
								pre,
								grids,
								mis,
								torsion_size,
								max_bfgs_steps,
								&visited
						);
					}else{
						bfgs(	&tmp,
								&g,
								&m,
								pre,
								grids,
								mis,
								torsion_size,
								max_bfgs_steps,
								&visited
						);
					}

					// set
					if (tmp.e < best_e) {
						set(&tmp, &m.rigid, &m.m_coords,
							mg->atoms, mg->m_num_movable_atoms, mis->epsilon_fl);

						best_out = tmp;
						get_heavy_atom_movable_coords(&best_out, &m, &best_coords); // get coords
						best_e = tmp.e;
					}

				}
			}
		}
	}
	results[gll] = best_out;
	coords[gll] = best_coords;
}
