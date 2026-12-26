! Event-gated feed-forward residual over a classical stress initial guess.
!
! The base candidate is
!   sigma_base = sigma_t + beta_eff * (sigma_t - sigma_{t-1}).
! A small 30-24-6 tanh MLP is evaluated only on reversal events
! (successive strain-increment tensor cosine <= CP_RESIDUAL_COS_MAX).
! It predicts a bounded six-component residual in the evolving crystal frame.
! No recurrent state is stored or advanced, so a closed gate skips the MLP.
      module online_predict
      use userinputs, only: maxnslip
      use utilities, only: jacobi
      implicit none
      integer, parameter :: ce=1000,ci=8,nh=24,nin=30
      integer, save :: omode=0,baserule=0
      logical, save :: silent=.false.
      character(len=260), save :: logname='W:\results\sparse_log.csv'
      real(8), save :: beta=0.5d0,alpha=1.d0,stepscale=0.004d0
      real(8), save :: cosmax=0.99d0,maxnorm=60.d0
      real(8), save :: w1(nh*nin),b1(nh),w2(6*nh),b2(6)
      real(8), save :: im(nin),isc(nin),om(6),osc(6)
      logical, save :: tvalid(ce,ci)=.false.
      logical, save :: taccept(ce,ci)=.false.,tused(ce,ci)=.false.
      real(8), save :: tdelta(ce,ci,6),tcos(ce,ci),tnorm(ce,ci)
      real(8), save :: tdstnorm(ce,ci),tslopenorm(ce,ci)
      real(8), save :: tstressnorm(ce,ci),tbeta(ce,ci)
      real(8), save :: lastdst(ce,ci,6),trialdst(ce,ci,6)
      logical, save :: lastdst_valid(ce,ci)=.false.
      real(8), save :: cached_dstran(6)=0.d0
      integer, save :: commits(ce,ci)=0,lastkinc(ce,ci)=-1
      integer, save :: iteracc(ce,ci)=0,curkinc=0,cur_el=1,cur_ip=1
      contains
      subroutine online_init()
      integer :: ios,u
      logical :: capset
      real(8) :: capasset
      character(len=32) :: modeenv,envvalue,ruleenv
      character(len=260) :: assetdir
      assetdir='.'
      capset=.false.
      call get_environment_variable('CP_ASSET_DIR',assetdir,status=ios)
      call get_environment_variable('CP_PREDICT_MODE',modeenv,status=ios)
      if(ios==0) then
      if(trim(modeenv)=='record') then
      omode=1
      elseif(trim(modeenv)=='classic') then
      omode=2
      elseif(trim(modeenv)=='hybrid') then
      omode=3
      else
      omode=0
      end if
      end if
      call get_environment_variable('CP_CLASSICAL_BETA',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) beta
      call get_environment_variable('CP_CLASSICAL_RULE',ruleenv,status=ios)
      if(ios==0) then
      if(trim(ruleenv)=='cos_power') baserule=1
      if(trim(ruleenv)=='step_size') baserule=2
      end if
      call get_environment_variable('CP_CLASSICAL_STEP_SCALE',envvalue,
     + status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) stepscale
      call get_environment_variable('CP_RESIDUAL_SCALE',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) alpha
      call get_environment_variable('CP_RESIDUAL_COS_MAX',envvalue,status=ios)
      if(ios==0) read(envvalue,*,iostat=ios) cosmax
      call get_environment_variable('CP_RESIDUAL_MAX_NORM',envvalue,status=ios)
      if(ios==0) then
      read(envvalue,*,iostat=ios) maxnorm
      capset=.true.
      end if
      call get_environment_variable('CP_PREDICT_LOG',logname,status=ios)
      call get_environment_variable('CP_PREDICT_SILENT',envvalue,status=ios)
      if(ios==0) then
      if(trim(envvalue)=='1') silent=.true.
      end if
      if(omode==0) return
      if(omode==3 .or. omode==2) then
      u=881
      open(u,file=trim(assetdir)//'\residual_mlp.bin',access='stream',
     + status='old',action='read',iostat=ios)
      if(ios/=0) then
      write(*,*) 'SPARSE_PRED open asset failed',ios
      omode=0
      return
      end if
      read(u) w1,b1,w2,b2,im,isc,om,osc,capasset
      close(u)
      if(.not.capset) maxnorm=capasset
      end if
      if(.not.silent) write(*,*) 'SPARSE_PRED initialized',omode,
     + baserule,beta,alpha,cosmax,maxnorm
      end subroutine

      real(8) function sigmoid_gate(x)
      real(8),intent(in)::x
      if(x>=0.d0) then
      sigmoid_gate=1.d0/(1.d0+exp(-x))
      else
      sigmoid_gate=exp(x)/(1.d0+exp(x))
      end if
      end function

      subroutine sparse_features(noel,npt,dfgrd,x)
      use globalvariables,only: statev_sigma_t,statev_gmatinv_t,
     + statev_gammasum_t
      integer,intent(in)::noel,npt
      real(8),intent(in)::dfgrd(3,3)
      real(8),intent(out)::x(nin)
      real(8) :: sg(6),sdv(12),g(3,3),gt(3,3),bmat(3,3),ev(3)
      real(8) :: vec(3,3),lb(3,3),henk(6),dst(6),steng(6),dsteng(6)
      integer :: i,j,k
      sg=statev_sigma_t(noel,npt,1:6)
      sdv=statev_gammasum_t(noel,npt,1:maxnslip)
      g=statev_gmatinv_t(noel,npt,:,:)
      gt=transpose(g)
      bmat=0.d0
      bmat(1,1)=sg(1);bmat(2,2)=sg(2);bmat(3,3)=sg(3)
      bmat(1,2)=sg(4);bmat(2,1)=sg(4)
      bmat(1,3)=sg(5);bmat(3,1)=sg(5)
      bmat(2,3)=sg(6);bmat(3,2)=sg(6)
      vec=matmul(matmul(g,bmat),gt)
      henk=(/vec(1,1),vec(2,2),vec(3,3),
     + vec(1,2),vec(1,3),vec(2,3)/)
! Current Hencky strain from DFGRD1, represented in the crystal frame.
      bmat=matmul(dfgrd,transpose(dfgrd))
      bmat=0.5d0*(bmat+transpose(bmat))
      call jacobi(bmat,3,ev,vec)
      lb=0.d0
      do i=1,3
      do j=1,3
      do k=1,3
      lb(i,j)=lb(i,j)+0.5d0*vec(i,k)*
     + log(max(ev(k),1.d-30))*vec(j,k)
      end do
      end do
      end do
      steng=(/lb(1,1),lb(2,2),lb(3,3),
     + 2.d0*lb(1,2),2.d0*lb(1,3),2.d0*lb(2,3)/)
      bmat=0.d0
      bmat(1,1)=steng(1);bmat(2,2)=steng(2);bmat(3,3)=steng(3)
      bmat(1,2)=steng(4)/2.d0;bmat(2,1)=bmat(1,2)
      bmat(1,3)=steng(5)/2.d0;bmat(3,1)=bmat(1,3)
      bmat(2,3)=steng(6)/2.d0;bmat(3,2)=bmat(2,3)
      vec=matmul(matmul(g,bmat),gt)
      dsteng=(/vec(1,1),vec(2,2),vec(3,3),
     + 2.d0*vec(1,2),2.d0*vec(1,3),2.d0*vec(2,3)/)
! Actual live DSTRAN rotated to the evolving crystal frame.
      dst=cached_dstran
      bmat=0.d0
      bmat(1,1)=dst(1);bmat(2,2)=dst(2);bmat(3,3)=dst(3)
      bmat(1,2)=dst(4)/2.d0;bmat(2,1)=bmat(1,2)
      bmat(1,3)=dst(5)/2.d0;bmat(3,1)=bmat(1,3)
      bmat(2,3)=dst(6)/2.d0;bmat(3,2)=bmat(2,3)
      vec=matmul(matmul(g,bmat),gt)
      dst=(/vec(1,1),vec(2,2),vec(3,3),
     + 2.d0*vec(1,2),2.d0*vec(1,3),2.d0*vec(2,3)/)
      x=0.d0
      x(1:6)=(henk-im(1:6))/isc(1:6)
      x(7:18)=0.d0
      x(13:18)=(dst-im(13:18))/isc(13:18)
      x(19:30)=(sdv-im(19:30))/isc(19:30)
! Feature slots 7:12 are the rotated current Hencky strain in the v3 ABI.
      x(7:12)=(dsteng-im(7:12))/isc(7:12)
      end subroutine

      subroutine online_predict_call(noel,npt,dfgrd,spred,usepred)
      use globalvariables,only: statev_sigma_t,statev_sigma_t2
      integer,intent(in)::noel,npt
      real(8),intent(in)::dfgrd(3,3)
      real(8),intent(out)::spred(6)
      logical,intent(out)::usepred
      integer :: i,j,h,m
      logical :: event,runmlp
      real(8) :: sg(6),sgprev(6),slope(6),base(6),candidate(6)
      real(8) :: rawdst(6),dotv,norma,normb,cosv,beff,betaout
      real(8) :: dstmag
      real(8) :: x(nin),hp(nh),outn(6),res(6),bmat(3,3),vec(3,3)
      real(8) :: g(3,3),gt(3,3),rn
      usepred=.false.
      spred=0.d0
      if(omode==0 .or. noel>ce .or. npt>ci) return
      cur_el=noel
      cur_ip=npt
      if(lastkinc(noel,npt)/=curkinc) then
      lastkinc(noel,npt)=curkinc
      iteracc(noel,npt)=0
      end if
      sg=statev_sigma_t(noel,npt,1:6)
      sgprev=statev_sigma_t2(noel,npt,1:6)
      slope=sg-sgprev
      rawdst=cached_dstran
      dstmag=sqrt(sum(rawdst(1:3)**2)+0.5d0*sum(rawdst(4:6)**2))
      if(lastdst_valid(noel,npt)) then
      dotv=sum(rawdst(1:3)*lastdst(noel,npt,1:3))
     + +0.5d0*sum(rawdst(4:6)*lastdst(noel,npt,4:6))
      norma=sqrt(sum(rawdst(1:3)**2)
     + +0.5d0*sum(rawdst(4:6)**2))
      normb=sqrt(sum(lastdst(noel,npt,1:3)**2)
     + +0.5d0*sum(lastdst(noel,npt,4:6)**2))
      cosv=dotv/max(norma*normb,1.d-30)
      else
      cosv=1.d0
      end if
      beff=beta
      if(baserule==1 .and. commits(noel,npt)>=2) then
      beff=beta*max(cosv,0.d0)**4.d0
      end if
      if(baserule==2 .and. commits(noel,npt)>=2) then
      beff=beta/(1.d0+dstmag/max(stepscale,1.d-12))
      end if
      base=sg
      if(commits(noel,npt)>=2) base=sg+beta*slope
      if(baserule==1 .and. commits(noel,npt)>=2) then
      base=sg+beff*slope
      end if
      if(baserule==2 .and. commits(noel,npt)>=2) then
      base=sg+beff*slope
      end if
      candidate=base
      trialdst(noel,npt,:)=rawdst
      event=(commits(noel,npt)>=2 .and. cosv<=cosmax)
      runmlp=(omode==3 .and. event .and. alpha/=0.d0)
      res=0.d0
      if(runmlp) then
      call sparse_features(noel,npt,dfgrd,x)
      do h=1,nh
      hp(h)=b1(h)
      do m=1,nin
      hp(h)=hp(h)+w1((h-1)*nin+m)*x(m)
      end do
      hp(h)=tanh(hp(h))
      end do
      do i=1,6
      outn(i)=b2(i)
      do h=1,nh
      outn(i)=outn(i)+w2((i-1)*nh+h)*hp(h)
      end do
      res(i)=outn(i)*osc(i)+om(i)
      end do
! Bound the correction, then rotate crystal -> global for UMAT sigma0.
      rn=sqrt(sum(res*res))
      if(rn>maxnorm .and. rn>0.d0) res=res*(maxnorm/rn)
      end if
      usepred=(omode==2 .or. omode==3)
      if(omode==3) then
      if(runmlp) then
      g=sparse_gmat(noel,npt)
      gt=transpose(g)
      bmat=0.d0
      bmat(1,1)=res(1);bmat(2,2)=res(2);bmat(3,3)=res(3)
      bmat(1,2)=res(4);bmat(2,1)=res(4)
      bmat(1,3)=res(5);bmat(3,1)=res(5)
      bmat(2,3)=res(6);bmat(3,2)=res(6)
      vec=matmul(matmul(gt,bmat),g)
      res=(/vec(1,1),vec(2,2),vec(3,3),
     + vec(1,2),vec(1,3),vec(2,3)/)
      candidate=base+alpha*res
      end if
      end if
      if(omode==2) candidate=base
      tvalid(noel,npt)=.true.
      taccept(noel,npt)=event
      tused(noel,npt)=runmlp
      tdelta(noel,npt,:)=candidate-sg
      tcos(noel,npt)=cosv
      tbeta(noel,npt)=beff
      tnorm(noel,npt)=sqrt(sum(res*res))
      tdstnorm(noel,npt)=dstmag
      tslopenorm(noel,npt)=sqrt(sum(slope*slope))
      tstressnorm(noel,npt)=sqrt(sum(sg*sg))
      spred=candidate
      end subroutine

      function sparse_gmat(noel,npt)
      use globalvariables,only: statev_gmatinv_t
      integer,intent(in)::noel,npt
      real(8)::sparse_gmat(3,3)
      sparse_gmat=statev_gmatinv_t(noel,npt,:,:)
      end function

      subroutine set_dstran(v)
      real(8),intent(in)::v(6)
      cached_dstran=v
      end subroutine
      subroutine get_dstran(v)
      real(8),intent(out)::v(6)
      v=cached_dstran
      end subroutine
      subroutine set_call_context(kinc,v)
      integer,intent(in)::kinc
      real(8),intent(in)::v(6)
      curkinc=kinc
      cached_dstran=v
      end subroutine
      subroutine online_add_iter(it)
      integer,intent(in)::it
      if(omode==0) return
      iteracc(cur_el,cur_ip)=iteracc(cur_el,cur_ip)+it
      end subroutine

      subroutine online_commit(kinc,kstep)
      integer,intent(in)::kinc,kstep
      integer::i,j,u,ios
      logical::ex
      if(omode==0) return
      if(silent) then
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j)) cycle
      commits(i,j)=commits(i,j)+1
      lastdst(i,j,:)=trialdst(i,j,:)
      lastdst_valid(i,j)=.true.
      tvalid(i,j)=.false.
      end do
      end do
      return
      end if
      inquire(file=trim(logname),exist=ex)
      u=878
      open(u,file=trim(logname),status='unknown',position='append',
     + action='write',iostat=ios)
      if(ios/=0) return
      if(.not.ex) then
      write(u,'(A)',advance='no')
     + 'mode,kinc,kstep,noel,npt,accept,used,stdmax,'
      write(u,'(A)') 'delta1,delta2,delta3,delta4,delta5,delta6,'
     + //'local_iters,gain_pred,cosine,dst_norm,slope_norm,'
     + //'stress_norm,beta_eff,res_norm'
      end if
      do i=1,ce
      do j=1,ci
      if(.not.tvalid(i,j)) cycle
      write(u,'(I0,6(",",I0),",",ES16.8,'
     + //'6(",",ES16.8),",",I0,7(",",ES16.8))')
     + omode,kinc,kstep,i,j,merge(1,0,taccept(i,j)),
     + merge(1,0,tused(i,j)),tnorm(i,j),tdelta(i,j,1:6),
     + iteracc(i,j),tnorm(i,j),tcos(i,j),tdstnorm(i,j),
     + tslopenorm(i,j),tstressnorm(i,j),tbeta(i,j),tnorm(i,j)
      commits(i,j)=commits(i,j)+1
      lastdst(i,j,:)=trialdst(i,j,:)
      lastdst_valid(i,j)=.true.
      tvalid(i,j)=.false.
      end do
      end do
      close(u)
      end subroutine
      end module online_predict
