use cosmos_flight::scenarios::ship_entry::*;
use cosmos_flight::simulation::*;
use cosmos_flight::guidance::descent::landing_site::relative_state;
use cosmos_flight::guidance::descent::belly_flop::glide_fall_miss;
use cosmos_flight::guidance::attitude_reference::closest_perpendicular;
struct R<'a>{ m:&'a ShipEntryMission<f64,9>, k:usize, last:f64, every:f64, ig:f64,d:[f64;3] }
impl FlightRecorder<f64,9> for R<'_> { fn record(&mut self, s:&FlightSample<f64,9>) {
  if s.thrust[0]==0.0 && norm(&s.thrust)==0.0 && s.navigation.altitude<1500.0 { let n=&s.navigation; let r=relative_state(&self.m.environment.planet,&self.m.site,n);
    let mi=glide_fall_miss(&self.m.burn,&self.m.glide.body_at(n.mach),&self.m.environment.planet,&self.m.environment.atmosphere,&self.m.site,n);
    let t=closest_perpendicular(&r.up,&cosmos_numerical::linear_algebra::fixed_size::scale(&r.position,-1.0)); self.ig=cosmos_numerical::linear_algebra::fixed_size::dot(&mi,&t);}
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
  if norm(&s.thrust)==0.0 && s.navigation.mach<2.5 {
   let nose=matrix_vector_product(&rotation_matrix(&n.quaternion),&[1.0,0.0,0.0]); let cn=matrix_vector_product(&rot,&[1.0,0.0,0.0]);
   let mv=glide_fall_miss(&self.m.burn,&self.m.glide.body_at(n.mach),&self.m.environment.planet,&self.m.environment.atmosphere,&self.m.site,n); let b=self.m.glide.body_at(n.mach);
   let h=|x:&[f64;3]| dot(x,&side).atan2(dot(x,&tosite)).to_degrees();
   let vt=dot(&r.velocity,&tosite); let vs=dot(&r.velocity,&side);
   println!("G t{:7.1} h{:6.0} hz{:6.0} vt{:6.1} vs{:6.1} vz{:6.1} M{:4.2} a{:5.1}/{:5.1} b{:5.1} hdg{:6.1}/{:6.1} err{:4.0}{:4.0}{:4.0} missT{:6.0} missS{:6.0} f{:?} tilt[{:.2} {:.2} {:.2}]",n.time,r.height,dot(&scale(&r.position,-1.0),&tosite),vt,vs,dot(&r.velocity,&up),n.mach,s.aerodynamic_angles.angle_of_attack.to_degrees(),v[2].atan2(v[0]).to_degrees(),s.aerodynamic_angles.sideslip.to_degrees(),h(&nose),h(&cn),e[0],e[1],e[2],dot(&mv,&tosite),dot(&mv,&side),d,b.least_tilt,b.reference_tilt,b.greatest_tilt); return; }
  let nose=matrix_vector_product(&rotation_matrix(&n.quaternion),&[1.0,0.0,0.0]);
  let cn=matrix_vector_product(&rot,&[1.0,0.0,0.0]);
  // tilt from the vertical in the plane of the first heading, positive away from the site approach
  if self.d==[0.0;3] || norm(&s.thrust)==0.0 { self.d=closest_perpendicular(&up,&nose); } let f=closest_perpendicular(&up,&self.d);
  let tl=|x:&[f64;3]| dot(x,&f).atan2(dot(x,&up)).to_degrees(); let _=(side,v,e,miss,d);
  println!("t{:7.1} h{:7.1} x{:7.1} vx{:6.1} vz{:6.1} tilt{:6.1} cmd{:6.1} w{:6.3} T{:5.0} g{:5.1} {:5.1} thr{:.2} {:.2} q{:5.0} BM{:4.1} s{:5.2}{:5.2} ho{} m{:.0}",n.time,r.height,dot(&r.position,&f),dot(&r.velocity,&f),dot(&r.velocity,&up),tl(&nose),tl(&cn),w[1],norm(&s.thrust)/1e3,s.state.gimbal[0].pitch.to_degrees(),s.state.gimbal[0].yaw.to_degrees(),s.command.throttle[0],s.command.throttle[1],n.dynamic_pressure,s.bending_moment/1e6,s.state.motion.generalized_displacement[1],s.state.motion.generalized_displacement[3],s.slosh_is_held as u8,s.mass);
}}
fn set(d:&mut ShipEntryDesign<f64>, k:&str, v:f64) { match k {
 "grate"=>d.glide_rate=[v;3], "gratep"=>d.glide_rate[1]=v, "gratey"=>d.glide_rate[2]=v,
 "gacc"=>{d.glide_acceleration[1]=v;d.glide_acceleration[2]=v}, "gmin"=>d.glide_least_angle=v.to_radians(), "marg"=>d.glide_flap_margin=v.to_radians(),
 "ref"=>d.glide_reference_tilt=v,"tau"=>d.glide_response_times[0]=v,"tlo"=>d.glide_response_times[1]=v,"bs"=>d.burn_shortfall=v,"thr"=>d.glide_heading_threshold=v,"wn"=>d.aerodynamic_gains.natural_frequency=v,
 "sw"=>d.switch_speed=v,"th1"=>d.first_throttle=v,"th2"=>d.second_throttle=v,"turn"=>d.turn_time=v,"tth"=>d.turn_throttle=v,"igm"=>d.ignition_margin=v,
 "ltilt"=>d.landing_tilt=v,"tdtilt"=>d.touchdown_tilt=v,"trate"=>d.tilt_rate=v,"ltgo"=>d.least_time_to_go=v,"align"=>d.alignment_angle=v,
 "lrate"=>d.landing_rate=v,"lacc"=>d.landing_acceleration=v,"lwn"=>d.landing_gains.natural_frequency=v,"lz"=>d.landing_gains.damping_ratio=v,"vtd"=>d.touchdown_speed=v,
 "n2"=>d.second_engine_count=v as usize, "up"=>d.update_period=v, "glim"=>d.guided_load_factor=v, "fr"=>d.final_range=v,"end"=>d.end_speed=v, _=>panic!("{k}")}}
fn main(){
 if std::env::args().nth(1).as_deref()==Some("F") {
  let args:Vec<String>=std::env::args().skip(2).collect(); let n:u32=args[0].parse().unwrap();
  const Z:usize=std::mem::size_of::<ShipEntryFlight<f64,9>>(); let path="/private/tmp/claude-501/s/521050664519/scratchpad/oracle/ship_entry/F.bin";
  let c=ShipEntryConfiguration::starbase(); let m=ShipEntryMission::starship(&c).unwrap();
  let begin=|i:u32| if i==0 {(FlightDispersions::none(),m.start)} else {m.dispersed_flight(&c.site,c.approach_azimuth,i-1).unwrap()};
  let states:Vec<ShipEntryFlight<f64,9>>= if let Ok(b)=std::fs::read(path) { b.chunks(Z).map(|x|{let a:[u8;Z]=x.try_into().unwrap(); unsafe{std::mem::transmute(a)}}).collect() } else {
    let v:Vec<_>=std::thread::scope(|sc|{ let h:Vec<_>=(0..n).map(|i|{ let m=&m; let begin=&begin; sc.spawn(move||{ let (d,mut f)=begin(i); while f.phase.index()<2 { if fly_ship_entry(m,&d,&mut f,&mut NoRecorder,50)!=ShipEntryStatus::Paused {break} } f }) }).collect(); h.into_iter().map(|h|h.join().unwrap()).collect() });
    let b:Vec<u8>=v.iter().flat_map(|f|{let a:[u8;Z]=unsafe{std::mem::transmute(*f)};a}).collect(); std::fs::write(path,b).unwrap(); v };
  std::thread::scope(|sc| for a in &args[1..] { let (states,begin)=(&states,&begin); sc.spawn(move || { let mut c=c; if a!="-" {for kv in a.split(','){let (k,v)=kv.split_once('=').unwrap(); set(&mut c.design,k,v.parse().unwrap());}}
   let m=ShipEntryMission::starship(&c).unwrap(); let mut out=String::new();
   for (i,f) in states.iter().enumerate() { let d=begin(i as u32).0; let mut f=*f; let mut r=R{m:&m,k:0,last:0.0,every:0.0,ig:0.0,d:[0.0;3]}; let o=fly_to_the_end(&m,&d,&mut f,&mut r); let e=&o.touchdown;
    out+=&format!("   {} ig{:.0} miss{:.0} d{:.1} s{:.1} t{:.1} {:?}\n",i,r.ig,e.miss,e.descent_speed,e.sideways_speed,e.tilt.to_degrees(),o.landing_shortfalls(&LandingCriteria::estimates())); }
   println!("{a}:\n{out}"); }); }); return; }
 if std::env::args().nth(1).as_deref()==Some("D") { // entry only, dispersed
  let args:Vec<String>=std::env::args().skip(2).collect();
  std::thread::scope(|sc| for a in &args { sc.spawn(move || { let mut c=ShipEntryConfiguration::starbase(); for kv in a.split(','){let (k,v)=kv.split_once('=').unwrap(); let v:f64=v.parse().unwrap(); if k=="rng" {c.interface.range=v} else {set(&mut c.design,k,v);}}
   let m=ShipEntryMission::starship(&c).unwrap(); let mut out=String::new();
   for i in 0..7u32 { let (d,mut f)= if i==0 {(FlightDispersions::none(),m.start)} else {m.dispersed_flight(&c.site,c.approach_azimuth,[0,3,5,10,14,19][i as usize-1]).unwrap()};
    while f.phase.index()<2 { let s=fly_ship_entry(&m,&d,&mut f,&mut NoRecorder,50); if s!=ShipEntryStatus::Paused {out+=&format!("{s:?}");break} }
    let mut g=f; let mut r=R{m:&m,k:0,last:0.0,every:0.0,ig:0.0,d:[0.0;3]}; fly_ship_entry(&m,&d,&mut g,&mut r,1);
    if let Some(p)=g.record.phase_start[2] { out+=&format!(" {:.2}:{:.1}km lim{} g{:.2} q{:.0} T{:.0}",d.density,p.distance_to_site/1e3,g.memory.limited_periods,g.summary.lateral_specific_force.value/9.80665,g.record.heat_flux.value/1e3,p.time); } }
   println!("{a}: {out}"); }); }); return; }
 let args:Vec<String>=std::env::args().skip(1).collect();
 let every:f64=args[0].parse().unwrap();
 let mut c=ShipEntryConfiguration::starbase();
 // common entry settings: "E:k=v"
 for a in &args[1..] { if let Some(x)=a.strip_prefix("E:"){ for kv in x.split(','){let (k,v)=kv.split_once('=').unwrap(); set(&mut c.design,k,v.parse().unwrap());}}}
 let m=ShipEntryMission::starship(&c).unwrap();
 let mut f=m.start;
 const Z:usize=std::mem::size_of::<ShipEntryFlight<f64,9>>(); let tag:String=args.iter().filter(|a|a.starts_with("E:")).map(|a|a.replace(":","_")).collect(); let cache=format!("/private/tmp/claude-501/s/521050664519/scratchpad/oracle/ship_entry/glide{tag}.bin"); let cache=cache.as_str();
 if let (Ok(b),true)=(std::fs::read(cache),true) { let b:[u8;Z]=b.try_into().unwrap(); f=unsafe{std::mem::transmute(b)}; } else {
 while f.phase.index()<2 { let s=fly_ship_entry(&m,&FlightDispersions::none(),&mut f,&mut NoRecorder,50); if s!=ShipEntryStatus::Paused {println!("{s:?}");return} }
 let b:[u8;Z]=unsafe{std::mem::transmute(f)}; std::fs::write(cache,b).unwrap(); }
 std::thread::scope(|sc| { for a in &args[1..] { if a.starts_with("E:"){continue} sc.spawn(move || {
  let mut c2=c; if a!="-" {for kv in a.split(','){let (k,v)=kv.split_once('=').unwrap(); set(&mut c2.design,k,v.parse().unwrap());}}
  let m2=match ShipEntryMission::starship(&c2){Ok(m)=>m,Err(e)=>{println!("{a}: {e:?}");return}};
  let mut g=f; let mut r=R{m:&m2,k:0,last:0.0,every,ig:0.0,d:[0.0;3]};
  let o=fly_to_the_end(&m2,&FlightDispersions::none(),&mut g,&mut r);
  let e=&o.touchdown; let p=|i:usize|o.record.phase_start[i].map(|x|(x.time.round(),x.altitude.round(),x.distance_to_site.round(),x.airspeed.round())).unwrap_or_default();
  println!("== {a}: ig{:.0} {:?} glide{:?} land{:?} t{:.1} h{:.2} miss{:.1} down{:.2} side{:.2} tilt{:.1} rate{:.1} left{:.0} err{:?} bm{:.2}@{:.0} sl{:.2} gim{:.1} lim{:?}",r.ig,o.status,p(2),p(3),e.time,e.height,e.miss,e.descent_speed,e.sideways_speed,e.tilt.to_degrees(),e.angular_rate.to_degrees(),e.usable_propellant,o.record.attitude_error.map(|x|x.value.to_degrees().round()),o.summary.bending_moment.value/1e6,o.summary.bending_moment.time,o.record.free_slosh.value,o.record.gimbal_angle.value.to_degrees(),o.exceeded_limits(&FlightLimits::of(&m2)));
 }); } }); }
