/*

   Copyright (c) 2006-2010, The Scripps Research Institute

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

   Author: Dr. Oleg Trott <ot14@columbia.edu>, 
           The Olson Lab, 
           The Scripps Research Institute

*/

#include <algorithm> // fill, etc

#if 0 // use binary cache 被注释掉
	// for some reason, binary archive gives four huge warnings in VC2008
	#include <boost/archive/binary_oarchive.hpp>
	#include <boost/archive/binary_iarchive.hpp>
	typedef boost::archive::binary_iarchive iarchive;
	typedef boost::archive::binary_oarchive oarchive;
#else // use text cache
	#include <boost/archive/text_oarchive.hpp>
	#include <boost/archive/text_iarchive.hpp>
	typedef boost::archive::text_iarchive iarchive;
	typedef boost::archive::text_oarchive oarchive;
#endif 

#include <boost/serialization/split_member.hpp>
#include <boost/filesystem/fstream.hpp>
#include <boost/static_assert.hpp>
#include "cache.h"
#include "file.h"
#include "szv_grid.h"

/*
	scoring_function_version=scoring_function_version_：string；
	·gd=gd_：有3个元素的grid_dim结构体数组；
	·slope=slope_：double；
	·atu=atom_typing_used_：atom_type结构体中枚举型变量t；
	·grids=num_atom_types(atom_typing_used_)，
	  atom_typing_used_：atom_type结构体中的枚举型变量t，为EL型返回11，AD型返回20，XS型返回17，SY型返回18 


*/
cache::cache(const std::string& scoring_function_version_, const grid_dims& gd_, fl slope_, atom_type::t atom_typing_used_) 
: scoring_function_version(scoring_function_version_), gd(gd_), slope(slope_), atu(atom_typing_used_), grids(num_atom_types(atom_typing_used_)) {}



/*
	input——m：model结构体，v：double
	output——e：double
	inter——atu：atom_type结构体中的枚举型变量t ；
	·nat（unint）——atu为EL型返回11，AD型返回20，XS型返回17，SY型返回18 ；
	·t（unint）——atu为EL型返回el，AD型返回ad，XS型返回xs，SY型返回sy,初始化 el=11; ad=20; xs=17; sy=18 ；
	· m.atoms：model结构体中的atom结构体向量；m.coords：vec结构体向量;
	· m.num_movable_atoms()：返回model结构体中的（unint）m_num_movable_atoms变量;
	·slope：double
	·函数主要功能：
		从i=0至m_num_movable_atoms，
		if(t >= nat)   则i++，直接进行下一次循环；
		else 
			g=grid结构体向量第t个元素别名；
			m_data（模板形参为double的arrat3d 类）的参数sz m_i, m_j, m_k同时>0则继续，否则终止程序；          
			e=e+g.evaluate(m.coords[i], slope, v)；
	    循环结束返回e；
*/
fl cache::eval      (const model& m, fl v) const { // needs m.coords
	fl e = 0;
	sz nat = num_atom_types(atu);			//atu：atom_type结构体中的枚举型变量t，为EL型返回11，AD型返回20，XS型返回17，SY型返回18 

	VINA_FOR(i, m.num_movable_atoms()) {	  //for(i=0;i<m_num_movable_atoms;i++)，
		const atom& a = m.atoms[i];           //atoms：atom结构体向量
		sz t = a.get(atu);					//atu：atom_type结构体中的枚举型变量t，初始化el=11; ad=20; xs=17; sy=18
		if(t >= nat) continue;              //条件成立直接进行下一次循环，不进行下面程序
		const grid& g = grids[t];           //grid结构体向量第t个元素别名
		assert(g.initialized());            //若m_data（模板形参为double的arrat3d 类）的参数sz m_i, m_j, m_k同时>0则返回1  否则0
		e += g.evaluate(m.coords[i], slope, v);   //slope：double，输出double类型的数，deriv指针为null 
	}
	return e;
}


/*
	input——m：model结构体，v：double
	output——e：double
	inter——atu：atom_type结构体中的枚举型变量t ；
	·nat（unint）——atu为EL型返回11，AD型返回20，XS型返回17，SY型返回18 ；
	·t（unint）——atu为EL型返回el，AD型返回ad，XS型返回xs，SY型返回sy,初始化 el=11; ad=20; xs=17; sy=18 ；
	· m.atoms：model结构体中的atom结构体向量；m.coords、 m.minus_forces：vec结构体向量;
	· m.num_movable_atoms()：返回model结构体中的（unint）m_num_movable_atoms变量;
	·slope：double
	·函数主要功能：
	从i=0至m_num_movable_atoms，
	if(t >= nat)   则i++并且结构体minus_forces中的data[0] = data[1] = data[2] = 0，然后直接进行下一次循环；
	else
	g=grid结构体向量第t个元素别名；
	定义了deriv：vec结构体
	m_data（模板形参为double的arrat3d 类）的参数sz m_i, m_j, m_k同时>0则继续，否则终止程序；
	e=e+g.evaluate(m.coords[i], slope, v，deriv)；
	m.minus_forces[i] = deriv;   //结构体赋值结构体
	循环结束返回e；

*/
fl cache::eval_deriv(      model& m, fl v) const { // needs m.coords, sets m.minus_forces
	fl e = 0;
	sz nat = num_atom_types(atu);

	VINA_FOR(i, m.num_movable_atoms()) {
		const atom& a = m.atoms[i];
		sz t = a.get(atu);
		if(t >= nat) { m.minus_forces[i].assign(0); continue; }//结构体minus_forces中的data[0] = data[1] = data[2] = 0
		const grid& g = grids[t];
		assert(g.initialized());
		vec deriv;
		e += g.evaluate(m.coords[i], slope, v, deriv);
		m.minus_forces[i] = deriv;
	}
	return e;
}
/*
* Added by Glinttsd
* Function to get grids
*/
std::vector<grid> cache::get_grids() const{
	return this->grids;
}
/*
* Added by Glinttsd
* Function to get atu
*/
int cache::get_atu() const {
	return this->atu;
}
/*
* Added by Glinttsd
* Function to get atu
*/
double cache::get_slope() const {
	return this->slope;
}


#if 0 // No longer doing I/O of the cache  被注释掉
void cache::read(const path& p) {
	ifile in(p, std::ios::binary);
	iarchive ar(in);
	ar >> *this;
}

void cache::write(const path& p) const {
	ofile out(p, std::ios::binary);
	oarchive ar(out);
	ar << *this;
}
#endif


/*
	序列化，可序列化的参数有scoring_function_version(string)、gd(grid_dims结构体)、
	atu（atom_type结构体中的枚举型变量t ）、grids（grid结构体向量）
*/
template<class Archive>
void cache::save(Archive& ar, const unsigned version) const {
	ar & scoring_function_version;
	ar & gd;
	ar & atu;
	ar & grids;
}


/*
	反序列化
	·name_tmp：string；
	·gd_tmp：grid_dims结构体；
	·atu_tmp：atom_type结构体中的枚举型变量t；
	·grids：grid结构体向量
	如果接受（load）的和发送（save）的不相同抛出异常
*/
template<class Archive>
void cache::load(Archive& ar, const unsigned version) {
	std::string name_tmp;       ar & name_tmp;       if(name_tmp != scoring_function_version) throw energy_mismatch();  //抛出异常
	grid_dims   gd_tmp;         ar &   gd_tmp;       if(!eq(gd_tmp, gd))                    throw grid_dims_mismatch();
	atom_type::t atu_tmp;       ar &  atu_tmp;       if(atu_tmp != atu)                       throw cache_mismatch();

	ar & grids;
}


/*
	input——m:model结构体，p：precalculate结构体
			 atom_types_needed：unint向量，display_progress：bool;
    inter——grids：grid结构体向量，gd：grid_dims结构体
*/

void cache::populate(const model& m, const precalculate& p, const szv& atom_types_needed, bool display_progress) {
	szv needed;                                     //unint向量
	VINA_FOR_IN(i, atom_types_needed) {            //for(i=0;i<atom_types_needed.size;i++)
		sz t = atom_types_needed[i];               //将atom_types_needed向量中的元素依次赋值给t
		if(!grids[t].initialized()) {              //grid结构体中三维double数组m_data的参数sz m_i, m_j, m_k同时>0则返回1  否则0
			needed.push_back(t);                   // needed向量末尾添加t
			grids[t].init(gd);                     //给grid结构体中的五个vec结构体赋值
		}
	} 


	if(needed.empty())                             //如果needed为空即上面grid结构体中三维double数组m_data的参数sz m_i, m_j, m_k同时>0
		return;                                    //函数返回空值 
												   //否则needed不为空
	flv affinities(needed.size());                 //double向量，和needed向量元素一样多

	sz nat = num_atom_types(atu);				   //atu：atom_type结构体中的枚举型变量t，为EL型返回11，AD型返回20，XS型返回17，SY型返回18

	grid& g = grids[needed.front()];               //needed.front()：返回needed第一个元素的引用

	const fl cutoff_sqr = p.cutoff_sqr();          //等于precalculate结构体中的m_cutoff_sqr

	grid_dims gd_reduced = szv_grid_dims(gd);      //gd：有3个元素的grid_dim结构体数组，给（grid_dims）tmp[i]的参数begin   end    n赋值  然后返回tmp
	szv_grid ig(m, gd_reduced, cutoff_sqr);        //给index[i]赋值    返回   m_data[index[0] + m_i*(index[1] + m_j*index[2])]      m_data是array3d<szv>类型       

	VINA_FOR(x, g.m_data.dim0()) {                  //for(x=0;x<m_i;x++)；m_i：array3d类中的成员变量
		VINA_FOR(y, g.m_data.dim1()) {              //for(y=0;y<m_j;y++)；m_j：array3d类中的成员变量
			VINA_FOR(z, g.m_data.dim2()) {          //for(z=0;z<m_k;z++)；m_k：array3d类中的成员变量
				std::fill(affinities.begin(), affinities.end(), 0); //对affinities向量填充0
				vec probe_coords;                  //定义一个vec结构体
				probe_coords = g.index_to_argument(x, y, z);
				/*m_init、m_factor_inv：grid结构体中的vec结构体，其都有三个变量
				vec（m_init[0] + m_factor_inv[0] * x,
					 m_init[1] + m_factor_inv[1] * y,
					 m_init[2] + m_factor_inv[2] * z ）
				*/
				const szv& possibilities = ig.possibilities(probe_coords);	//给index[i]赋值    返回   m_data[index[0] + m_i*(index[1] + m_j*index[2])]，index、 m_data是array3d<szv>类型
				VINA_FOR_IN(possibilities_i, possibilities) {				//for(possibilities_i=0;possibilities_i<possibilities.size;possibilities_i++)
					const sz i = possibilities[possibilities_i];			//将possibilities向量元素依次赋值给i
					const atom& a = m.grid_atoms[i];						//grid_atoms向量的atom结构体依次引用为a
					const sz t1 = a.get(atu);								//atu：atom_type结构体中的枚举型变量t，初始化el=11; ad=20; xs=17; sy=18
					
					if(t1 >= nat) continue;									// 条件成立直接进行下一次循环，不进行下面程序
					const fl r2 = vec_distance_sqr(a.coords, probe_coords);
					/*
						demo:vec a.coords(4,4,4)
						     vec probe_coords(1,2,3)
						  r2 = vec_distance_sqr(a,b)
						//r2 = (4-1)^2+(4-2)^2+(4-3)^2=14 
					*/

					if(r2 <= cutoff_sqr) {                                 
						VINA_FOR_IN(j, needed) {                           //for(j=0;j<needed.size;j++)
							const sz t2 = needed[j];                       //将needed向量元素依次赋值给t2
							assert(t2 < nat);
							const sz type_pair_index = triangular_matrix_index_permissive(num_atom_types(atu), t1, t2);
							/*atu：EL型返回11;AD型返回20;XS型返回17;SY型返回18
							在t2 < num_atom_types(atu)，t1< num_atom_types(atu)情况下，
		                    若t1 <= t2，返回t1 + t2*(t2+1)/2；
		                    否则返回t2 + t1*(t1+1)/2	
							*/
							affinities[j] += p.eval_fast(type_pair_index, r2);
						}
					}           //if(r2 <= cutoff_sqr)结束
				}               //for(possibilities_i=0;possibilities_i<possibilities.size;possibilities_i++)结束
				VINA_FOR_IN(j, needed) {						//for(j=0;j<needed.size;j++)
					sz t = needed[j];							//将needed向量元素依次赋值给t
					assert(t < nat);
					grids[t].m_data(x, y, z) = affinities[j];   // m_data[x+ m_i*(y + m_j*z)]=affinities[j]
				}
			}               //for(z=0;z<m_k;z++)结束
		}					//for(y=0;y<m_j;y++)结束
	}						//for(x=0;x<m_i;x++)结束
}

bool cache::m_data_check(const szv_grid ig)const {
	//Check if m_data is too large
	size_t max_m_data_size = 0;
	for (int i = 0; i < ig.m_data.m_data.size(); i++) {
		size_t m_data_size = ig.m_data.m_data[i].size();
		if (m_data_size > max_m_data_size)max_m_data_size = m_data_size;
	}
	return(		ig.m_data.dim0() <= MAX_M_DATA_MI
			||	ig.m_data.dim1() <= MAX_M_DATA_MJ
			||	ig.m_data.dim2() <= MAX_M_DATA_MK
			||	max_m_data_size <= MAX_NUM_OF_EVERY_M_DATA_ELEMENT);
	//end Check
}
