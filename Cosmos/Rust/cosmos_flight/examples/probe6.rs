use cosmos_flight::scenarios::ship_entry::*;
use cosmos_flight::simulation::*;
use cosmos_flight::guidance::descent::landing_site::relative_state;
use cosmos_flight::guidance::descent::belly_flop::glide_fall_miss;
use cosmos_numerical::linear_algebra::fixed_size::norm;
use cosmos_flight::guidance::attitude_reference::closest_perpendicular;
struct R<'a>{ m:&'a ShipEntryMission<f64,9>, k:usize, last:f64, every:f64 }
impl FlightRecorder<f64,9> for R<'_> { fn record(&mut self, s:&FlightSample<f64,9>) {
  if self.every<=0.0 || s.state.time < self.last+self.every {return}
  self.last=s.state.time; self.k+=1;
  let n=&s.navigation; let r=relative_state(&self.m.environment.planet,&self.m.site,n);
  let miss=if s.state.time>1100.0 && s.thrust[0]==0.0 {norm(&glide_fall_miss(&self.m.burn,&self.m.glide.body_at(n.mach),&self.m.environment.planet,&self.m.environment.atmosphere,&self.m.site,n))} else {0.0};
  // command alpha
  let q=&s.command.attitude.quaternion; let rot=cosmos_numerical::linear_algebra::fixed_size::rotation_matrix(q);
  let v=cosmos_numerical::linear_algebra::fixed_size::transpose_vector_product(&rot,&n.air_relative_velocity);
  let d=[0,1,2,3].map(|i|s.state.deflection[i].to_degrees().round());
  let w=s.state.motion.angular_velocity;
  use cosmos_numerical::linear_algebra::fixed_size::*;
  let e=hamilton_product(&conjugate(&n.quaternion),q); let sg=if e[0]<0.0{-2.0}else{2.0}; let e=[1,2,3].map(|i|(sg*e[i]).to_degrees().round());
  let up=r.up; let tosite=closest_perpendicular(&up,&scale(&r.position,-1.0)); let side=cross(&up,&tosite);
  let nose=matrix_vector_product(&rotation_matrix(&n.quaternion),&[1.0,0.0,0.0]);
  let hdg=dot(&nose,&side).atan2(dot(&nose,&tosite)).to_degrees(); let el=dot(&nose,&up).asin().to_degrees();
  let vt=dot(&r.velocity,&tosite); let vs=dot(&r.velocity,&side);
  print!("err{:4.0}{:4.0}{:4.0} hdg{:6.1} el{:5.1} vt{:6.1} vs{:6.1} ",e[0],e[1],e[2],hdg,el,vt,vs);
  println!("t{:7.1} h{:7.0} hz{:7.0} V{:6.1} vz{:6.1} M{:4.2} q{:5.0} a{:5.1}/{:5.1} b{:5.1}/{:5.1} w {:5.2} {:5.2} {:5.2} f{:?} miss{:6.0} T{:5.0} g {:4.1} {:4.1} BM{:4.1} eta{:5.2}{:5.2}{:5.2}{:5.2} ho{}", n.time,r.height,norm(&cosmos_numerical::linear_algebra::fixed_size::add_scaled(&r.position,-r.height,&r.up)),norm(&n.air_relative_velocity),cosmos_numerical::linear_algebra::fixed_size::dot(&r.velocity,&r.up),n.mach,n.dynamic_pressure,
   s.aerodynamic_angles.angle_of_attack.to_degrees(), v[2].atan2(v[0]).to_degrees(), s.aerodynamic_angles.sideslip.to_degrees(), (v[1]/norm(&v)).asin().to_degrees(), w[0],w[1],w[2], d, miss, norm(&s.thrust)/1e3, s.state.gimbal[0].pitch.to_degrees(), s.state.gimbal[0].yaw.to_degrees(), s.bending_moment/1e6, s.state.motion.generalized_displacement[0],s.state.motion.generalized_displacement[1],s.state.motion.generalized_displacement[2],s.state.motion.generalized_displacement[3], s.slosh_is_held as u8);
}}
fn set(d:&mut ShipEntryDesign<f64>, k:&str, v:f64) { match k {
 "grate"=>d.glide_rate=[v;3], "gratep"=>d.glide_rate[1]=v, "gratey"=>d.glide_rate[2]=v,
 "gacc"=>{d.glide_acceleration[1]=v;d.glide_acceleration[2]=v}, "gmin"=>d.glide_least_angle=v.to_radians(), "marg"=>d.glide_flap_margin=v.to_radians(),
 "ref"=>d.glide_reference_tilt=v,"tau"=>d.glide_response_time=v,"thr"=>d.glide_heading_threshold=v,"wn"=>d.aerodynamic_gains.natural_frequency=v,
 "sw"=>d.switch_speed=v,"th1"=>d.first_throttle=v,"th2"=>d.second_throttle=v,"turn"=>d.turn_time=v,"tth"=>d.turn_throttle=v,"igm"=>d.ignition_margin=v,
 "ltilt"=>d.landing_tilt=v,"tdtilt"=>d.touchdown_tilt=v,"trate"=>d.tilt_rate=v,"ltgo"=>d.least_time_to_go=v,"align"=>d.alignment_angle=v,
 "lrate"=>d.landing_rate=v,"lacc"=>d.landing_acceleration=v,"lwn"=>d.landing_gains.natural_frequency=v,"lz"=>d.landing_gains.damping_ratio=v,"vtd"=>d.touchdown_speed=v,
 "fr"=>d.final_range=v,"end"=>d.end_speed=v, _=>panic!("{k}")}}
fn main(){
 let args:Vec<String>=std::env::args().skip(1).collect();
 let every:f64=args[0].parse().unwrap();
 let mut c=ShipEntryConfiguration::starbase();
 // common entry settings: "E:k=v"
 for a in &args[1..] { if let Some(x)=a.strip_prefix("E:"){ for kv in x.split(','){let (k,v)=kv.split_once('=').unwrap(); set(&mut c.design,k,v.parse().unwrap());}}}
 let m=ShipEntryMission::starship(&c).unwrap();
 let mut f=m.start;
 while f.phase.index()<2 { let s=fly_ship_entry(&m,&FlightDispersions::none(),&mut f,&mut NoRecorder,50); if s!=ShipEntryStatus::Paused {println!("{s:?}");return} }
 for a in &args[1..] { if a.starts_with("E:"){continue}
  let mut c2=c; if a!="-" {for kv in a.split(','){let (k,v)=kv.split_once('=').unwrap(); set(&mut c2.design,k,v.parse().unwrap());}}
  let m2=match ShipEntryMission::starship(&c2){Ok(m)=>m,Err(e)=>{println!("{a}: {e:?}");continue}};
  let mut g=f; let mut r=R{m:&m2,k:0,last:0.0,every};
  let o=fly_to_the_end(&m2,&FlightDispersions::none(),&mut g,&mut r);
  let e=&o.touchdown; let p=|i:usize|o.record.phase_start[i].map(|x|(x.time.round(),x.altitude.round(),x.distance_to_site.round(),x.airspeed.round())).unwrap_or_default();
  println!("== {a}: {:?} glide{:?} land{:?} t{:.1} h{:.2} miss{:.1} down{:.2} side{:.2} tilt{:.1} rate{:.1} left{:.0} err{:?} bm{:.2}@{:.0} sl{:.2} gim{:.1} lim{:?}",o.status,p(2),p(3),e.time,e.height,e.miss,e.descent_speed,e.sideways_speed,e.tilt.to_degrees(),e.angular_rate.to_degrees(),e.usable_propellant,o.record.attitude_error.map(|x|x.value.to_degrees().round()),o.summary.bending_moment.value/1e6,o.summary.bending_moment.time,o.record.free_slosh.value,o.record.gimbal_angle.value.to_degrees(),o.exceeded_limits(&FlightLimits::of(&c2.design,4.5)));
 }}
