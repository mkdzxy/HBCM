classdef HBCMCache < handle
properties
 entries
 kernel
 hits=0
 misses=0
 invalidations=0
end
methods
 function obj=HBCMCache(B,kernel),obj.kernel=kernel; obj.entries=cell(B,1);end
 function f=get(obj,b,x,k,ell,delta,u)
  [f,obj.entries{b},hit]=cost_predict_cached(x,k,ell,delta,u,obj.entries{b},obj.kernel);
  obj.hits=obj.hits+hit;obj.misses=obj.misses+~hit;
 end
 function invalidate(obj,b),obj.entries{b}=[];obj.invalidations=obj.invalidations+1;end
 function assertCounts(obj,B)
  assert(obj.hits==2*B&&obj.misses==B&&obj.invalidations==B,'Fast:CacheSchedule');
  assert(all(cellfun(@isempty,obj.entries)),'Fast:StaleCache');
 end
 function s=audit(obj),s=struct('hits',obj.hits,'misses',obj.misses,'invalidations',obj.invalidations);end
end
end

function [f,cache,hit]=cost_predict_cached(x,k,ell,delta,u,cache,kernel)
% Use explicit complete keys, never cache only by network identity.
hit=~isempty(cache)&&isequal(cache.x,x)&&isequal(cache.k,k)&&isequal(cache.ell,ell)&&isequal(cache.delta,delta)&&isequal(cache.u,u);
if hit,f=cache.f;return;end
f=cost_predict(x,k,ell,delta,u,kernel);
cache=struct('x',x,'k',k,'ell',ell,'delta',delta,'u',u,'f',f);
end
